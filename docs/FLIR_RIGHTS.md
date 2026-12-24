# FLIR data used by Sensors06 and Sensors09

Sensors06 evaluated 2,854 test frames. The 45-fit Sensors10–13 queue excludes thermal training. Sensors09 would mix HIT-UAV with up to 1,500 training and 300 validation frames from the [pinned Hugging Face version](https://huggingface.co/datasets/Francesco/flir-camera-objects/blob/84d6a2506ce7524e3315d8e399e21642b187101d/README.md).

## Attribution and scope

The dataset card directs users to Roboflow for licensing. [Roboflow 100, flir camera objects](https://universe.roboflow.com/roboflow-100/flir-camera-objects) credits [Ruud Krinkels, Thermal Imaging](https://universe.roboflow.com/thermal-imaging-0hwfw/flir-data-set). Both pages indicate [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit the sources, retain notices, link the license and identify modifications when sharing covered material. Sensors09 converts images to grayscale at 640 × 512, removes exact duplicates, rescales boxes and maps three classes.

[Teledyne FLIR](https://oem.flir.com/solutions/automotive/adas-dataset-form/) describes algorithm training as an intended use. Its [v2 README](https://adas-dataset-v2.flirconservator.com/dataset/README.txt) points to a [separate agreement](https://www.flir.com/oem/adas/adas-dataset-agree/) whose text could not be verified. The [CC grant](https://creativecommons.org/licenses/by/4.0/legalcode.en#s1) covers only rights the licensor can grant. Authority over the underlying frames and equivalence to the official v2 distribution remain unconfirmed. The official archive is not a drop-in replacement for the pinned Parquet splits.

## Draft inquiry for ADAS-Support@flir.com

Could you provide the applicable terms for FLIR images in the Roboflow 100 flir-camera-objects dataset mirrored at https://huggingface.co/datasets/Francesco/flir-camera-objects? Does the stated CC BY 4.0 license cover the underlying frames? May we train and evaluate a detector using this copy on private Kaggle GPUs, retain private checkpoints and publish aggregate scores? If a direct download from FLIR is required, please identify the applicable version and terms.
