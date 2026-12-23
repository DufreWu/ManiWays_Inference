import math
import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.schedulers.scheduling_dpmsolver_multistep import \
    DPMSolverMultistepScheduler

from models.hub_mixin import CompatiblePyTorchModelHubMixin
from models.rdt.model import RDT


class RDTRunner(
        nn.Module, 
        CompatiblePyTorchModelHubMixin, 
        repo_url="https://huggingface.co/robotics-diffusion-transformer/rdt-1b"
    ):
    def __init__(self, *, action_dim, pred_horizon, config, 
                 lang_token_dim, img_token_dim, state_token_dim, 
                 max_lang_cond_len, img_cond_len, lang_pos_embed_config=None, 
                 img_pos_embed_config=None, dtype=torch.bfloat16):
        super(RDTRunner, self).__init__()
        style = config.get("body_style") if config.get("body_style", {}).get("enabled") else None
        from models.body_style_aux import optimization_settings
        injection, self.style_auxiliary_settings = optimization_settings(style) if style else ("cross_attention", None)
        # Create diffusion model
        hidden_size = config['rdt']['hidden_size']
        self.model = RDT(
            output_dim=action_dim,
            horizon=pred_horizon,
            hidden_size=hidden_size,
            depth=config['rdt']['depth'],
            num_heads=config['rdt']['num_heads'],
            max_lang_cond_len=max_lang_cond_len,
            img_cond_len=img_cond_len,
            lang_pos_embed_config=lang_pos_embed_config,
            img_pos_embed_config=img_pos_embed_config,
            dtype=dtype,
            **({"style_injection": injection} if injection != "cross_attention" else {}),
        )

        # Create adpators for various conditional inputs
        self.lang_adaptor = self.build_condition_adapter(
            config['lang_adaptor'], 
            in_features=lang_token_dim, 
            out_features=hidden_size
        )
        self.img_adaptor = self.build_condition_adapter(
            config['img_adaptor'], 
            in_features=img_token_dim, 
            out_features=hidden_size
        )
        # A `state` refers to an action or a proprioception vector
        self.state_adaptor = self.build_condition_adapter(
            config['state_adaptor'], 
            in_features=state_token_dim * 2,    # state + state mask (indicator)
            out_features=hidden_size
        )
        
        # Create the noise scheduler
        noise_scheduler_config = config['noise_scheduler']
        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=noise_scheduler_config['num_train_timesteps'],
            beta_schedule=noise_scheduler_config['beta_schedule'],
            prediction_type=noise_scheduler_config['prediction_type'],
            clip_sample=noise_scheduler_config['clip_sample'],
        )
        self.noise_scheduler_sample = DPMSolverMultistepScheduler(
            num_train_timesteps=noise_scheduler_config['num_train_timesteps'],
            beta_schedule=noise_scheduler_config['beta_schedule'],
            prediction_type=noise_scheduler_config['prediction_type'],
        )

        self.num_train_timesteps = noise_scheduler_config['num_train_timesteps']
        self.num_inference_timesteps = noise_scheduler_config['num_inference_timesteps']
        self.prediction_type = noise_scheduler_config['prediction_type']

        self.pred_horizon = pred_horizon
        self.action_dim = action_dim

        self.body_style_config = config.get("body_style") if config.get("body_style", {}).get("enabled") else None
        from models.body_style import z_dropout_probability
        self.z_dropout_probability = z_dropout_probability(self.body_style_config)
        if self.body_style_config is not None:
            from models.body_style import JointPosterior, ConditionalGaussianPrior, action_focus_settings

            style = self.body_style_config
            if action_focus_settings(style["loss"]) is not None and self.prediction_type != "sample":
                raise ValueError("V4 action focus requires prediction_type=sample")
            mode, fit_weight = style["loss"].get("kl_mode", "conditional"), style["loss"].get("prior_fit_weight")
            if (mode not in ("conditional", "fixed_reference")
                    or (mode == "fixed_reference" and (isinstance(fit_weight, bool)
                        or not isinstance(fit_weight, (int, float)) or not math.isfinite(fit_weight) or fit_weight < 0))
                    or (mode == "conditional" and fit_weight is not None)
                    or (mode == "fixed_reference" and style["loss"].get("spread_weight", 0.) != 0)):
                raise ValueError("Fixed-reference KL requires explicit nonnegative prior_fit_weight and spread_weight=0; conditional mode has no Prior fit term")
            from models.body_style import effective_body_kappa
            effective_body_kappa(style)
            spread_weight = style["loss"].get("spread_weight", 0.)
            spread_budget = style["loss"].get("spread_budget")
            if (isinstance(spread_weight, bool) or not isinstance(spread_weight, (int, float))
                    or not math.isfinite(spread_weight) or spread_weight < 0
                    or ((spread_weight > 0 or spread_budget is not None)
                        and (isinstance(spread_budget, bool) or not isinstance(spread_budget, (int, float))
                             or not math.isfinite(spread_budget) or spread_budget <= 0))):
                raise ValueError("Spread needs nonnegative spread_weight and an explicit positive spread_budget when enabled")
            if (not math.isfinite(style["calibration"]["alpha"]) or style["calibration"]["alpha"] <= 0
                    or any(not math.isfinite(style["loss"][key]) or style["loss"][key] < 0
                           for key in ("body_weight", "kl_weight"))
                    or type(style["loss"]["kl_warmup_updates"]) is not int
                    or style["loss"]["kl_warmup_updates"] < 0):
                raise ValueError("Invalid fixed Body Style loss calibration/weights/warmup")
            # Additional modules must not advance the original RDT/action RNG stream.
            with torch.random.fork_rng(devices=[]):
                torch.set_rng_state(torch.Generator().manual_seed(style["seed"]).get_state())
                self.posterior = JointPosterior(latent_dim=style["latent_dim"], **style["posterior"])
                torch.set_rng_state(torch.Generator().manual_seed(style["seed"]+1).get_state())
                self.prior = ConditionalGaussianPrior(image_dim=img_token_dim, lang_dim=lang_token_dim,
                                                      state_dim=state_token_dim, latent_dim=style["latent_dim"],
                                                      **style["prior"])
                torch.set_rng_state(torch.Generator().manual_seed(style["seed"]+2).get_state())
                self.style_projection = nn.Linear(style["latent_dim"], hidden_size)
            if self.z_dropout_probability:
                self.style_null_z = nn.Parameter(torch.zeros(style['latent_dim'], dtype=torch.float32))
            auxiliary = self.style_auxiliary_settings
            if auxiliary is not None:
                if self.prediction_type != "sample" or pred_horizon != 64:
                    raise ValueError("Style auxiliary branches require sample prediction and native64 horizon")
                if auxiliary["mode"] == "generation":
                    from models.body_style_aux import DifferentiableBodyGeometry
                    if self.num_inference_timesteps != 5:
                        raise ValueError("Generation body supervision requires the original5 denoising steps")
                    self.body_geometry = DifferentiableBodyGeometry(style["auxiliary"]["bindings"]["kinematics"])
                elif auxiliary["timestep_max"] >= self.num_train_timesteps:
                    raise ValueError("Conflict timestep range exceeds the actual training scheduler")

        print("Diffusion params: %e" % sum(
            [p.numel() for p in self.model.parameters()] + 
            [p.numel() for p in self.lang_adaptor.parameters()] + 
            [p.numel() for p in self.img_adaptor.parameters()] + 
            [p.numel() for p in self.state_adaptor.parameters()]))
    
    def build_condition_adapter(
        self, projector_type, in_features, out_features):
        projector = None
        if projector_type == 'linear':
            projector = nn.Linear(in_features, out_features)
        else:
            mlp_gelu_match = re.match(r'^mlp(\d+)x_gelu$', projector_type)
            if mlp_gelu_match:
                mlp_depth = int(mlp_gelu_match.group(1))
                modules = [nn.Linear(in_features, out_features)]
                for _ in range(1, mlp_depth):
                    modules.append(nn.GELU(approximate="tanh"))
                    modules.append(nn.Linear(out_features, out_features))
                projector = nn.Sequential(*modules)

        if projector is None:
            raise ValueError(f'Unknown projector type: {projector_type}')

        return projector
    
    def adapt_conditions(self, lang_tokens, img_tokens, state_tokens):
        '''
        lang_tokens: (batch_size, lang_len, lang_token_dim)
        img_tokens: (batch_size, img_len, img_token_dim)
        state_tokens: (batch_size, state_len, state_token_dim)
        
        return: adpated (..., hidden_size) for all input tokens
        '''
        adpated_lang = self.lang_adaptor(lang_tokens)
        adpated_img = self.img_adaptor(img_tokens)
        adpated_state = self.state_adaptor(state_tokens)

        return adpated_lang, adpated_img, adpated_state

    def conditional_sample(self, lang_cond, lang_attn_mask, img_cond, 
                           state_traj, action_mask, ctrl_freqs, *, style_token=None,
                           initial_noise=None, checkpointing=False, generator=None, noise_observer=None,
                           initial_noise_scale=1.0, guidance_reference_token=None, guidance_scale=1.0):
        '''
        lang_cond: language conditional data, (batch_size, lang_len, hidden_size).
        lang_attn_mask: (batch_size, lang_len), a mask for valid language tokens,
            which should be True-False bool tensor.
        img_cond: image conditional data, (batch_size, img_len, hidden_size).
        state_traj: (batch_size, 1, hidden_size), state trajectory.
        action_mask: (batch_size, 1, action_dim), a 0-1 **float** tensor
            indicating the valid action dimensions.
        ctrl_freqs: (batch_size,), control frequency for each sample.
        
        return: (batch_size, horizon, action_dim)
        '''
        device = state_traj.device
        dtype = state_traj.dtype
        if not math.isfinite(guidance_scale) or guidance_scale < 1:
            raise ValueError("Guidance scale must be finite and >= 1")
        if guidance_scale != 1 and (guidance_reference_token is None or style_token is None or checkpointing):
            raise ValueError("Guidance requires both Style tokens and inference without checkpointing")
        if initial_noise is not None and (generator is not None or noise_observer is not None):
            raise ValueError("Explicit initial noise cannot be combined with a sampling generator/observer")
        noisy_action = torch.randn(
            size=(state_traj.shape[0], self.pred_horizon, self.action_dim), 
            dtype=dtype, device=device, **({"generator": generator} if generator is not None else {})) if initial_noise is None else initial_noise
        if noisy_action.shape != (len(state_traj), self.pred_horizon, self.action_dim):
            raise ValueError("Initial action noise has an invalid shape")
        if noise_observer is not None:
            noise_observer(noisy_action)
        if not math.isfinite(initial_noise_scale) or not 0 <= initial_noise_scale <= 1:
            raise ValueError("Initial noise scale must be finite and in [0, 1]")
        if initial_noise_scale != 1:
            noisy_action = noisy_action * initial_noise_scale
        action_mask = action_mask.expand(-1, self.pred_horizon, -1)
        # Auxiliary calls use the same native scheduler with independent per-call
        # history. Only core forwards are checkpointed; scheduler updates are not recomputed.
        scheduler = (self.noise_scheduler_sample if initial_noise is None
                     else DPMSolverMultistepScheduler.from_config(self.noise_scheduler_sample.config))
    
        # Set step values
        scheduler.set_timesteps(self.num_inference_timesteps)
        
        for t in scheduler.timesteps:
            # Prepare state-action trajectory
            action_traj = torch.cat([noisy_action, action_mask], dim=2)
            action_traj = self.state_adaptor(action_traj)
            state_action_traj = torch.cat([state_traj, action_traj], dim=1)
            
            # Predict the model output
            if checkpointing:
                from torch.utils.checkpoint import checkpoint
                model_output = checkpoint(self.model, state_action_traj, ctrl_freqs,
                                          t.unsqueeze(-1).to(device), lang_cond, img_cond,
                                          lang_mask=lang_attn_mask, style_token=style_token,
                                          use_reentrant=False, preserve_rng_state=True)
            else:
                model_output = self.model(state_action_traj, ctrl_freqs,
                                    t.unsqueeze(-1).to(device),
                                    lang_cond, img_cond, lang_mask=lang_attn_mask,
                                    **({"style_token": style_token} if style_token is not None else {}))
            
            if guidance_scale != 1:
                reference_output = self.model(state_action_traj, ctrl_freqs,
                    t.unsqueeze(-1).to(device), lang_cond, img_cond, lang_mask=lang_attn_mask,
                    style_token=guidance_reference_token)
                model_output = reference_output + guidance_scale * (model_output - reference_output)

            # Compute previous actions: x_t -> x_t-1
            noisy_action = scheduler.step(
                model_output, t, noisy_action,
                **({"generator": generator} if generator is not None else {})).prev_sample
            noisy_action = noisy_action.to(state_traj.dtype)
        
        # Finally apply the action mask to mask invalid action dimensions
        noisy_action = noisy_action * action_mask

        return noisy_action
    
    # ========= Train  ============
    def compute_loss(self, lang_tokens, lang_attn_mask, img_tokens, 
                     state_tokens, action_gt, action_mask, ctrl_freqs, *, style_token=None,
                     action_focus=None, action_statistics=None
                    ) -> torch.Tensor:
        '''
        lang_tokens: (batch_size, lang_len, lang_token_dim)
        lang_attn_mask: (batch_size, lang_len), a mask for valid language tokens,
            which should be True-False bool tensor.
        img_tokens: (batch_size, img_len, img_token_dim)
        state_tokens: (batch_size, 1, state_token_dim)
        action_gt: (batch_size, horizon, state_token_dim), ground-truth actions for supervision
        action_mask: (batch_size, 1, state_token_dim), a 0-1 **float** tensor.
        ctrl_freqs: (batch_size,), control frequency for each sample.
        
        return: loss_value, a scalar tensor
        '''
        batch_size = lang_tokens.shape[0]
        device = lang_tokens.device  

        # Sample noise that we'll add to the actions
        noise = torch.randn(
            action_gt.shape, dtype=action_gt.dtype, device=device
        )
        # Sample random diffusion timesteps
        timesteps = torch.randint(
            0, self.num_train_timesteps, 
            (batch_size,), device=device
        ).long()
        # Add noise to the clean actions according to the noise magnitude at each timestep
        # (this is the forward diffusion process)
        noisy_action = self.noise_scheduler.add_noise(
            action_gt, noise, timesteps)
        
        # Concatenate the state and action tokens to form the input sequence
        state_action_traj = torch.cat([state_tokens, noisy_action], dim=1)
        # Append the action mask to the input sequence
        action_mask = action_mask.expand(-1, state_action_traj.shape[1], -1)
        state_action_traj = torch.cat([state_action_traj, action_mask], dim=2)
        # Align the dimension with the hidden size
        lang_cond, img_cond, state_action_traj = self.adapt_conditions(
            lang_tokens, img_tokens, state_action_traj)
        # Predict the denoised result
        pred = self.model(state_action_traj, ctrl_freqs, 
                          timesteps, lang_cond, img_cond, 
                          lang_mask=lang_attn_mask,
                          **({"style_token": style_token} if style_token is not None else {}))

        pred_type = self.prediction_type 
        if pred_type == 'epsilon':
            target = noise
        elif pred_type == 'sample':
            target = action_gt
        else:
            raise ValueError(f"Unsupported prediction type {pred_type}")

        if action_focus is not None:
            from models.body_style import action_focus_settings, focused_action_loss

            if self.body_style_config is None:
                raise ValueError("V4 action focus requires Body Style")
            settings = action_focus_settings(self.body_style_config["loss"])
            if settings is None or pred_type != "sample":
                raise ValueError("V4 action focus requires enabled weighting and prediction_type=sample")
            alpha = self.noise_scheduler.alphas_cumprod.to(device=device)[timesteps]
            loss, statistics = focused_action_loss(pred, target, action_focus, alpha, settings)
            if action_statistics is not None:
                action_statistics.update(statistics)
            return loss
        loss = F.mse_loss(pred, target)
        return loss

    def _style_condition(self, z, batch_size):
        if self.body_style_config is None:
            if z is not None:
                raise ValueError("Style z requires an explicitly enabled Body Style model")
            return None
        if z is None or z.shape != (batch_size, self.body_style_config["latent_dim"]):
            raise ValueError("Style-enabled prediction requires an explicit global z [batch,latent_dim]")
        return self.style_projection(z.float()).unsqueeze(1)

    def compute_style_loss(self, lang_tokens, lang_attn_mask, img_tokens, state_tokens,
                           action_gt, action_mask, ctrl_freqs, *, style_batch, optimizer_step=0,
                           auxiliary_batch=None, auxiliary_rng=None):
        from models.body_style import sample_gaussian, diagonal_gaussian_kl, body_difference_loss, posterior_spread_loss

        style = self.body_style_config
        if style is None or type(optimizer_step) is not int or optimizer_step < 0:
            raise ValueError("Style loss requires enabled modules and a nonnegative optimizer update")
        mean, logvar = self.posterior(style_batch["joint_trajectory"], style_batch["joint_valid_mask"])
        anchors, chunks = style_batch["anchor_demo_indices"], style_batch["chunk_to_anchor"]
        weights = style_batch["anchor_weights"].float()
        if (anchors.dtype != torch.long or anchors.ndim != 1 or len(anchors) != len(torch.unique(anchors))
                or (anchors < 0).any() or (anchors >= len(mean)).any()
                or weights.shape != anchors.shape or not torch.isfinite(weights).all() or (weights <= 0).any()
                or chunks.dtype != torch.long or chunks.shape != (len(action_gt),)
                or (chunks < 0).any() or (chunks >= len(anchors)).any()):
            raise ValueError("Invalid unique anchors, multiplicities or chunk-to-anchor mapping")
        q_mean, q_logvar = mean[anchors], logvar[anchors]
        p_mean, p_logvar = self.prior(style_batch["initial_img_tokens"], style_batch["initial_image_token_mask"],
                                      style_batch["initial_states"], style_batch["initial_lang_tokens"],
                                      style_batch["initial_lang_mask"])
        # One fresh sample per unique anchor in this forward; chunks share its graph.
        z = sample_gaussian(q_mean, q_logvar)
        from models.body_style import action_focus_settings

        action_statistics = {}
        action_options = {}
        if action_focus_settings(style["loss"]) is not None:
            if "chunk_action_focus" not in style_batch:
                raise ValueError("V4 requires elbow-derived focus metadata for every action chunk")
            action_options = {"action_focus": style_batch["chunk_action_focus"],
                              "action_statistics": action_statistics}
        decoder_z = z[chunks]
        if self.z_dropout_probability:
            drop = style_batch.get('z_condition_drop_mask')
            if (drop is None or drop.dtype != torch.bool or drop.shape != (len(action_gt),)
                    or drop.device != decoder_z.device):
                raise ValueError('z dropout requires an independent per-action bool mask on the latent device')
            decoder_z = torch.where(drop[:, None], self.style_null_z[None, :], decoder_z)
        elif style_batch.get('z_condition_drop_mask') is not None:
            raise ValueError('z dropout mask supplied to a disabled model')
        action = self.compute_loss(lang_tokens, lang_attn_mask, img_tokens, state_tokens, action_gt,
                                   action_mask, ctrl_freqs, style_token=self._style_condition(decoder_z, len(action_gt)),
                                   **action_options)
        from models.body_style import effective_body_kappa
        kappa = effective_body_kappa(style)
        body = body_difference_loss(mean, style_batch["pair_indices"], style_batch["pair_targets"],
                                    kappa)
        settings = style["loss"]
        fixed_reference = settings.get("kl_mode", "conditional") == "fixed_reference"
        if fixed_reference:
            kl_dimensions = diagonal_gaussian_kl(q_mean, q_logvar, torch.zeros_like(q_mean),
                                                 torch.zeros_like(q_logvar), reduction="dimensions")
        else:
            kl_dimensions = diagonal_gaussian_kl(q_mean, q_logvar, p_mean, p_logvar, reduction="dimensions")
        kl_by_dimension = (kl_dimensions*weights[:, None]).sum(dim=0)/weights.sum()
        kl = kl_by_dimension.sum()
        warmup = settings["kl_warmup_updates"]
        beta = settings["kl_weight"]*min((optimizer_step+1)/warmup, 1) if warmup else settings["kl_weight"]
        weighted_body, weighted_kl = settings["body_weight"]*body, beta*kl
        pair_indices = style_batch["pair_indices"]
        latent_distances = torch.linalg.vector_norm(mean.detach()[pair_indices[:, 0]]-mean.detach()[pair_indices[:, 1]], dim=-1)
        gt_distances = style_batch["pair_targets"].detach().float()
        strata = style_batch.get("pair_strata")
        if strata is not None and (strata.dtype != torch.long or strata.shape != gt_distances.shape
                                   or strata.device != gt_distances.device or (strata < 0).any() or (strata >= 6).any()):
            raise ValueError("BodyDiff strata must be same/cross-scene x near/mid/far indices in 0..5")
        result = {"loss": action+weighted_body+weighted_kl, "action_loss": action,
                  "body_loss": body, "kl_loss": kl, "weighted_body_loss": weighted_body,
                  "weighted_kl_loss": weighted_kl, "kl_weight": kl.new_tensor(beta),
                  "anchor_draws": weights.sum().detach(), "unique_anchors": kl.new_tensor(len(anchors)),
                  "body_pairs": kl.new_tensor(len(style_batch["pair_indices"])),
                  "body_skipped": kl.new_tensor(int(len(pair_indices) == 0)),
                  "mu_std": q_mean.detach().std(dim=0, unbiased=False).mean(),
                  "posterior_logvar_min": q_logvar.detach().min(), "posterior_logvar_max": q_logvar.detach().max(),
                  "prior_logvar_min": p_logvar.detach().min(), "prior_logvar_max": p_logvar.detach().max()}
        result.update(action_statistics)
        if self.z_dropout_probability:
            result.update(z_dropout_fraction=drop.float().mean(),
                          z_dropout_probability=kl.new_tensor(self.z_dropout_probability),
                          z_null_norm=self.style_null_z.detach().norm())
        result.update({f"body_{name}": value.detach()
                       for name, value in style_batch.get("pair_sampling_stats", {}).items()})
        kl_prefix = "reference_kl" if fixed_reference else "kl"
        result.update({f"{kl_prefix}_dim_{index}": value.detach() for index, value in enumerate(kl_by_dimension)})
        if fixed_reference:
            # This fit updates only the learned Prior. Action sampling and the
            # fixed-reference KL above retain the full Posterior computation graph.
            fit_dimensions = diagonal_gaussian_kl(q_mean.detach(), q_logvar.detach(), p_mean, p_logvar,
                                                  reduction="dimensions")
            fit_by_dimension = (fit_dimensions * weights[:, None]).sum(dim=0) / weights.sum()
            fit = fit_by_dimension.sum()
            weighted_fit = settings["prior_fit_weight"] * fit
            result["loss"] = result["loss"] + weighted_fit
            result.update(reference_kl_loss=result.pop("kl_loss"),
                          weighted_reference_kl_loss=result.pop("weighted_kl_loss"),
                          reference_kl_weight=result.pop("kl_weight"),
                          prior_fit_kl_loss=fit, weighted_prior_fit_kl_loss=weighted_fit,
                          prior_fit_weight=kl.new_tensor(settings["prior_fit_weight"]))
            result.update({f"prior_fit_kl_dim_{index}": value.detach() for index, value in enumerate(fit_by_dimension)})
            with torch.no_grad():
                q_trace, p_trace = q_logvar.detach().exp().sum(dim=-1), p_logvar.detach().exp().sum(dim=-1)
                average = lambda values: (values * weights).sum() / weights.sum()
                result.update(posterior_trace_mean=average(q_trace), prior_trace_mean=average(p_trace),
                              posterior_spread_rms_mean=average((2 * q_trace).sqrt()),
                              prior_spread_rms_mean=average((2 * p_trace).sqrt()))
        spread_weight = settings.get("spread_weight", 0.)
        if spread_weight > 0:
            budget = settings["spread_budget"]
            per_demo = posterior_spread_loss(q_logvar, budget, reduction="none")
            spread = (per_demo * weights).sum() / weights.sum()
            weighted_spread = spread_weight * spread
            result["loss"] = result["loss"] + weighted_spread
            with torch.no_grad():
                q_trace = q_logvar.detach().exp().sum(dim=-1)
                p_trace = p_logvar.detach().exp().sum(dim=-1)
                q_rms, p_rms = (2 * q_trace).sqrt(), (2 * p_trace).sqrt()
                average = lambda values: (values * weights).sum() / weights.sum()
                result.update(posterior_trace_mean=average(q_trace), prior_trace_mean=average(p_trace),
                              posterior_spread_rms_mean=average(q_rms), prior_spread_rms_mean=average(p_rms),
                              spread_exceeded_fraction=average((q_rms > budget).float()),
                              spread_budget=kl.new_tensor(budget), spread_weight=kl.new_tensor(spread_weight))
            result.update(spread_loss=spread, weighted_spread_loss=weighted_spread)
        if len(pair_indices):
            result.update({"body_gt_mean": gt_distances.mean(), "body_latent_mean": latent_distances.mean(),
                           "body_abs_error": (latent_distances-kappa*gt_distances).abs().mean()})
        if strata is not None:
            residual = latent_distances-kappa*gt_distances
            for index, name in enumerate(("same_near", "same_mid", "same_far", "cross_near", "cross_mid", "cross_far")):
                selected = strata == index
                prefix = f"body_{name}"
                result[f"{prefix}_pairs"] = selected.sum().detach()
                if selected.any():
                    result.update({f"{prefix}_gt_mean": gt_distances[selected].mean(),
                                   f"{prefix}_latent_mean": latent_distances[selected].mean(),
                                   f"{prefix}_stress_mean": residual[selected].square().mean(),
                                   f"{prefix}_abs_error": residual[selected].abs().mean()})
        if self.style_auxiliary_settings is not None:
            if auxiliary_batch is None or auxiliary_rng is None:
                raise ValueError("Enabled auxiliary training requires its own verified batch and RNG")
            with auxiliary_rng.use():
                raw_aux, statistics = self.compute_auxiliary_loss(auxiliary_batch)
            settings = self.style_auxiliary_settings
            ratio = len(auxiliary_batch["actions"])/len(action_gt) if settings["mode"] == "conflict" else 1.
            weighted_aux = settings["weight"]*ratio*raw_aux
            result["loss"] = result["loss"] + weighted_aux
            result.update(aux_loss=raw_aux, weighted_aux_loss=weighted_aux,
                          action_loss_unweighted=action, aux_weight=raw_aux.new_tensor(settings["weight"]),
                          aux_sample_ratio=raw_aux.new_tensor(ratio), **statistics)
        elif auxiliary_batch is not None or auxiliary_rng is not None:
            raise ValueError("Auxiliary samples supplied to a disabled route")
        return result

    def compute_auxiliary_loss(self, batch):
        """Only RDT/adaptors and Style projection receive additional gradients."""
        settings = self.style_auxiliary_settings
        if settings is None:
            raise ValueError("No auxiliary route is enabled")
        from data.hdf5_pickcube_dataset import STATE_INDICES
        from models.body_style_aux import physical_arm_targets

        targets = batch["actions"]
        count = len(targets)
        if count != 2*settings["pairs"] or targets.shape[1:] != (64, self.action_dim):
            raise ValueError("Auxiliary actions must be native64 targets in consecutive A/B pairs")
        from models.body_style_aux import prefix_distance_setting
        distance_key, threshold = prefix_distance_setting(settings)
        distances = batch["pair_distances_rad" if distance_key == "min_distance_rad" else "pair_distances_m"].float()
        if (distances.shape != (settings["pairs"],) or not torch.isfinite(distances).all()
                or (distances < threshold).any()):
            raise ValueError("Auxiliary pair violates the native64 body-distance threshold")
        with torch.no_grad():
            means, _ = self.posterior(batch["joint_trajectory"], batch["joint_valid_mask"])
            z = means[batch["demo_indices"]].detach()
        token = self._style_condition(z, count)
        mask = batch["action_mask"]
        states = torch.cat((batch["initial_states"][:, None], mask), dim=-1)
        lang, image, state = self.adapt_conditions(batch["initial_lang_tokens"], batch["initial_img_tokens"], states)
        noise = torch.randn((settings["pairs"], 64, self.action_dim), device=state.device,
                            dtype=state.dtype).repeat_interleave(2, dim=0)
        statistics = dict(aux_pairs=targets.new_tensor(settings["pairs"]), aux_samples=targets.new_tensor(count),
                          aux_distance_mean=distances.mean().detach(), aux_distance_min=distances.min().detach(),
                          aux_distance_max=distances.max().detach())
        if settings["mode"] == "generation":
            prediction = self.conditional_sample(lang, batch["initial_lang_mask"], image, state,
                                                  mask, batch["ctrl_freqs"], style_token=token,
                                                  initial_noise=noise, checkpointing=settings["checkpointing"])
            bounds = self.body_style_config["auxiliary"]["bindings"]
            joints = physical_arm_targets(prediction, bounds["action_min"], bounds["action_max"], STATE_INDICES[:7])
            predicted_body = self.body_geometry(joints)
            target_body = self.body_geometry(batch["target_joints"].float()).detach()
            loss = (predicted_body-target_body).square().sum(dim=-1).mean()
        else:
            times = torch.randint(settings["timestep_min"], settings["timestep_max"]+1,
                                  (settings["pairs"],), device=state.device).repeat_interleave(2)
            swapped = torch.arange(count, device=state.device).reshape(-1, 2).flip(1).flatten()
            noisy = self.noise_scheduler.add_noise(targets[swapped], noise, times)
            action = self.state_adaptor(torch.cat((noisy, mask.expand(-1, 64, -1)), dim=-1))
            prediction = self.model(torch.cat((state, action), dim=1), batch["ctrl_freqs"], times,
                                    lang, image, lang_mask=batch["initial_lang_mask"], style_token=token)
            loss = F.mse_loss(prediction, targets)
            alpha = self.noise_scheduler.alphas_cumprod.to(state.device)[times].float()
            statistics.update(aux_timestep_mean=times.float().mean(), aux_timestep_min=times.min(),
                              aux_timestep_max=times.max(), aux_alpha_mean=alpha.mean(),
                              aux_snr_mean=(alpha/(1-alpha)).mean())
        return loss, statistics
    
    # ========= Inference  ============
    def predict_action(self, lang_tokens, lang_attn_mask, img_tokens, state_tokens,
                       action_mask, ctrl_freqs, *, style_z=None, generator=None, noise_observer=None,
                       initial_noise_scale=1.0, guidance_reference_z=None, guidance_scale=1.0):
        '''
        lang_tokens: (batch_size, lang_len, lang_token_dim)
        lang_attn_mask: (batch_size, lang_len), a mask for valid language tokens,
            which should be True-False bool tensor.
        img_tokens: (batch_size, img_len, img_token_dim)
        state_tokens: (batch_size, 1, state_token_dim)
        action_mask: (batch_size, 1, action_dim),
            which should be a 0-1 **float** tensor.
        ctrl_freqs: (batch_size,), control frequency for each sample.
        
        return: (batch_size, horizon, action_dim), predicted action sequence
        '''
        style_token = self._style_condition(style_z, len(state_tokens))
        # Prepare the state and conditions
        state_tokens = torch.cat([state_tokens, action_mask], dim=2)
        lang_cond, img_cond, state_traj = self.adapt_conditions(
            lang_tokens, img_tokens, state_tokens)
        
        # Run sampling
        action_pred = self.conditional_sample(
            lang_cond, lang_attn_mask, img_cond, 
            state_traj, action_mask, ctrl_freqs,
            **({"style_token": style_token} if style_token is not None else {}),
            **({"generator": generator} if generator is not None else {}),
            **({"noise_observer": noise_observer} if noise_observer is not None else {}),
            **({"initial_noise_scale": initial_noise_scale} if initial_noise_scale != 1 else {}),
            **({"guidance_reference_token": self._style_condition(guidance_reference_z, len(state_tokens)),
                "guidance_scale": guidance_scale} if guidance_scale != 1 else {}),
        )
        
        return action_pred
    
    def forward(self, *args, style_batch=None, optimizer_step=0, **kwargs):
        if self.body_style_config is not None:
            if style_batch is None:
                raise ValueError("Style training requires a demonstration batch; no silent BC fallback")
            return self.compute_style_loss(*args, style_batch=style_batch, optimizer_step=optimizer_step, **kwargs)
        if style_batch is not None:
            raise ValueError("Demonstration batches require an explicitly enabled Body Style model")
        return self.compute_loss(*args, **kwargs)
