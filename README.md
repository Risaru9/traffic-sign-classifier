# Traffic sign classifier

A small neural network that recognises 43 kinds of road signs. I trained it from scratch, without a pretrained model. On the 12,630 official test photos of the German Traffic Sign Recognition Benchmark (GTSRB), it gets **96.6%** right.

![Eight test photos with the model's answer. Seven are correct; the last one, "General caution", is mistaken for "Traffic signals"](examples.png)

*These examples were picked by hand. One mistake is included on purpose.*

## About this project

This was a submission for a Dicoding machine learning class. I used an AI assistant to help write the code.

## Results

| Data | Photos | Accuracy |
|---|---:|---:|
| Training | 31,372 | 99.84% |
| Validation | 7,829 | 98.35% |
| **Official test** | **12,630** | **96.63%** |

The macro F1 score on the test photos is 0.948. The weakest signs:

| Sign | Found by the model |
|---|---:|
| Beware of ice/snow | 68.7% of 150 |
| End of no passing | 78.3% of 60 |
| End of no passing for vehicles over 3.5 t | 78.9% of 90 |

Scores for every sign are in [`reports/classification_report.csv`](reports/classification_report.csv).

## How it works

1. **Clean the data.** Exact duplicate photos are removed, 8 in total.
2. **Split fairly.** GTSRB contains many frames of the same physical sign. All frames of one sign stay on the same side of the training and validation split, so the model cannot score well just by remembering a sign.
3. **Prepare each photo.** Contrast is evened out and the photo is resized to 32 × 32 pixels.
4. **Train.** Six convolution layers in three blocks, with dropout. Training photos are slightly rotated, shifted and zoomed. They are never flipped, because that can change what a sign means.
5. **Choose the model by validation loss.** The official test photos are only used for the final score.
6. **Export** to SavedModel, TensorFlow Lite and TensorFlow.js.

## Known limits

- It only names a sign that has already been cropped. It does not find signs in a street photo.
- It was tested on German signs only, not on Indonesian ones.
- A high confidence score does not guarantee a correct answer.
- This is a learning project, not a safety system.

## Try it

You need Python 3.10, because TensorFlow 2.10 does not support newer versions.

```bash
pip install -r requirements.txt
python inference.py your-sign.jpg
```

It prints the three most likely signs. Use a photo cropped closely around one sign.

To train it again, run `notebook.ipynb` from top to bottom. It downloads the dataset into a `data` folder next to this project folder.

The notes in the notebook are in Indonesian.

## Data

J. Stallkamp, M. Schlipsing, J. Salmen, C. Igel. *The German Traffic Sign Recognition Benchmark: A multi-class classification competition.* IJCNN 2011. [DOI](https://doi.org/10.1109/IJCNN.2011.6033395) · [Dataset](https://benchmark.ini.rub.de/)

---

Built by [Rizal Mahardika Putra](https://rizal-mahardika.vercel.app)
