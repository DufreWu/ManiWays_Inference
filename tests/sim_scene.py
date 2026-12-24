def scene():
    """Artificial vertical chain for collision tests only."""
    return dict(mdh=[[0, 0, .2, 0]] * 7,
                link_spheres=[[i, 0, 0, 0, .01] for i in range(1, 8)],
                obstacle_spheres=[[4, 0, 0, .1]],
                stop_margin_rad=[.01]*7, stop_margin_m=.02)
