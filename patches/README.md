# tt-metal patches

None. The encoder runs on tt-metal `v0.81.0-rc1` (`18b718f8cc9c9f15ecec754e28489d1dc915dd81`) unmodified.

At this tag, `ttnn.open_device(dispatch_core_config=ttnn.DispatchCoreConfig(ttnn.DispatchCoreType.ETH))` gives the full 12x10 Tensix grid (`code/tt_rad_dino/tt/device.py`), so no ETH-dispatch patch is needed.
