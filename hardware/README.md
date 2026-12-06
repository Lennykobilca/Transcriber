# Transcriber meeting recorder: 3D-printed enclosure

![The assembled recorder](photo.jpg)

A self-contained meeting recorder running Transcriber on an NVIDIA Jetson Orin Nano Super, with the screen sitting on top of the
board and the microphone array beside it.

## What you need

**Electronics**
- NVIDIA Jetson Orin Nano Super developer kit (8 GB)
- Waveshare 7.9-inch HDMI touch screen (1280 x 400)
- reSpeaker XVF3800 USB microphone array
- HDMI and USB cables for the screen, USB cable for the microphone

**Printed parts from other designers** (not included here - download them from their pages and check their licenses)
- Waveshare 7.9-inch HDMI display case: <https://www.printables.com/model/1769991-waveshare-79-hdmi-display-case>
- Jetson Orin Nano case (with CSI port): <https://makerworld.com/en/models/2152694-jetson-orin-nano-case-now-with-csi-port>

**Printed parts in this folder** (STEP for editing, STL for slicing)

| Part | Files | What it does |
|---|---|---|
| Housing Base | `step/Housing Base.step`, `stl/Housing Base.stl` | surrounds the Jetson case |
| Screen Mount | `step/Screen Mount.step`, `stl/Screen Mount.stl` | holds the screen case on top of the housing |

**Hardware**
- 3 x M3 x 8 mm screws
- 3 x M3 x 6 mm heat-set inserts

## Assembly

1. Print the two parts above and the two cases from the other designers.
2. Press the three M3 x 6 mm heat-set inserts into the Screen Mount with a soldering iron.
3. Put the Jetson in its case and set the case into the Housing Base.
4. Fit the screen into its case and attach it to the Screen Mount.
5. Join the Screen Mount to the Housing Base with the three M3 x 8 mm screws.
6. Connect the screen and the reSpeaker, then install Transcriber on the Jetson (see the main [README](../README.md#install)).

## License

The files in this folder are licensed under [CC BY 4.0](LICENSE): use and change them freely, with credit.
