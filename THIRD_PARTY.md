# Models and data by others

The code is under the MIT licence. These parts come from others:

| Part | Source | Licence | What was changed |
|---|---|---|---|
| `shopfloor/models/person_n.onnx` | [D-FINE](https://github.com/Peterande/D-FINE), checkpoint `dfine_n_coco` | [Apache-2.0](licenses/Apache-2.0.txt) | Exported to ONNX for 384x640 pictures, only the person class kept |
| `shopfloor/models/shelf.onnx` | MobileNetV3-small features from [timm](https://github.com/huggingface/pytorch-image-models) | [Apache-2.0](licenses/Apache-2.0.txt) | Own classifier trained on top |
| Footage behind `eval/detections`, `demo/floor.jpg`, `demo/replay.json` and the pictures in `docs/images` | [MEVA](https://mevadata.org), camera G421, Kitware Inc. and IARPA | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Reduced to 5 frames a second and 1280x720, then to boxes. People are drawn as shapes or blocks |
| Shop photos in `demo/` and the 141 training photos | [Open Images](https://storage.googleapis.com/openimages/web/index.html), photographers listed in [docs/photo_credits.csv](docs/photo_credits.csv) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | Cropped into cells for training |

The three demo photos (also in the screenshots): "Chobani yogurts used to be here. #recalll" by [Arnold Gatilao](https://www.flickr.com/photos/arndog/9684370596); "Supermarket just behind Tohoku Region Pacific Coast Earthquake" by [Dick Thomas Johnson](https://www.flickr.com/photos/31029865@N06/6010087453); "Koulutusesitteitä hyllyssä" by [Entressen kirjasto](https://www.flickr.com/photos/entressenkirjasto/3079692638). They were resized.

The person detector was trained by its authors on COCO, and the MobileNet features on ImageNet.
Those datasets have their own terms for the pictures. The published weights are Apache-2.0.

Ultralytics YOLO is the usual choice for this kind of work. It was left out on purpose: its AGPL-3.0
licence asks a business to publish its own code or to buy a licence.
