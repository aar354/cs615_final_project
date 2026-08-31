import pytest

from scripts.evaluate import validate_comparison_samples
from surgical_seg.data import Sample


def test_comparison_samples_use_video_to_disambiguate_frames():
    samples = [
        Sample("image-a", "mask-a", "video52", "frame_552_endo"),
        Sample("image-b", "mask-b", "video55", "frame_552_endo"),
    ]
    requested = validate_comparison_samples(
        ["video52/frame_552_endo", "video55/frame_552_endo", "video52/frame_552_endo"],
        samples,
    )
    assert requested == ["video52/frame_552_endo", "video55/frame_552_endo"]

    with pytest.raises(ValueError, match="VIDEO/FRAME"):
        validate_comparison_samples(["frame_552_endo"], samples)
    with pytest.raises(ValueError, match="not in the test split"):
        validate_comparison_samples(["video17/frame_552_endo"], samples)
