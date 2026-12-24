"""Shared RGB view geometry for the A033 policy and lossless transport."""


class PickCubeViews:
    # Training framing of the 1280x720 cameras.
    _CAMERA_SHAPE = (720, 1280)
    _FIXED_COLUMNS = slice(280, 1000)  # centered 720x720
    _WRIST_COLUMNS = slice(400, 1264)  # columns 400-1263, padded to a square
    _WRIST_SIZE = (384, 320)
    _WRIST_PADDING = 32

    @classmethod
    def training_view(cls, image, protocol_view, native_image_size=(384, 384)):
        """Reproduce the training crop instead of stretching the full frame."""
        import cv2

        if image.shape[:2] != cls._CAMERA_SHAPE or native_image_size != (384, 384):
            raise ValueError(
                f"PickCube camera {protocol_view} is {image.shape[1]}x{image.shape[0]}; "
                f"expected 1280x720 for a 384x384 policy or the native "
                f"{native_image_size[1]}x{native_image_size[0]}"
            )
        if protocol_view != "wrist":
            return cv2.resize(
                image[:, cls._FIXED_COLUMNS], (384, 384), interpolation=cv2.INTER_AREA)
        resized = cv2.resize(
            image[:, cls._WRIST_COLUMNS], cls._WRIST_SIZE, interpolation=cv2.INTER_AREA)
        return cv2.copyMakeBorder(
            resized, cls._WRIST_PADDING, cls._WRIST_PADDING, 0, 0,
            cv2.BORDER_CONSTANT, value=(0, 0, 0))
