# Medical image classification: feedforward network vs CNN

Two neural networks trained from scratch, without pretrained weights, to recognize seven types of skin lesion in dermoscopy photos. The feedforward network sees the image as one long row of pixels. The CNN keeps the image structure. Comparing them shows what the convolutions add.

This is a learning project, not a diagnostic tool.

## Results

Scores on the official ISIC 2018 test set (1,512 images), as mean ± standard deviation over three runs with different random seeds:

| Model | Parameters | Balanced accuracy | Macro ROC AUC | Accuracy |
|---|---|---|---|---|
| Always predict "nevus" | 0 | 0.143 | 0.500 | 0.601 |
| Feedforward network | 9.68 M | 0.275 ± 0.031 | 0.728 ± 0.021 | 0.413 ± 0.013 |
| **CNN** | **2.61 M** | **0.478 ± 0.011** | **0.858 ± 0.012** | **0.567 ± 0.014** |

Balanced accuracy is the average recall over the seven classes, and it is the main score here. About 60% of the test images are ordinary moles (nevi), so a model that always answers "nevus" gets 60% accuracy while it misses every melanoma. Both networks are trained with class weights, which costs plain accuracy but makes them look for the rare classes too.

![CNN confusion matrix](results/cnn/seed42/confusion_matrix.png)

What the numbers show:

- The CNN scores much higher than the feedforward network with about a quarter of the parameters.
- The CNN finds about half of the melanomas (recall 0.50), and about 31% of its melanoma predictions are right. That is far too low for clinical use.
- The feedforward network has a higher melanoma recall (0.60), but only because it predicts melanoma too often: 19% of those predictions are right.
- The smallest classes are the hardest. Dermatofibroma has 98 training images, and the CNN finds 36% of the test cases.

All metrics, ROC curves and training curves are in [`results/`](results).

## Data

[ISIC 2018 Challenge, Task 3](https://challenge.isic-archive.com/data/#2018) (HAM10000): 10,015 training images and a separate test set of 1,512 images. The seven classes are melanoma (MEL), nevus (NV), basal cell carcinoma (BCC), actinic keratosis (AKIEC), benign keratosis (BKL), dermatofibroma (DF) and vascular lesion (VASC).

Many lesions were photographed more than once. The validation set (1,431 images) is therefore split off **by lesion**, so photos of the same lesion are never in both training and validation. Images are center-cropped and resized to 112 × 112 pixels.

The images are licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) and are not stored in this repository. `prepare_data.py` downloads them.

## How it works

- **CNN:** four convolution layers (32, 32, 64, 64 filters), each followed by batch normalization and ReLU, with max pooling after every second one, then dense layers of 64 and 16 units. Training images are randomly flipped, rotated, zoomed and changed in contrast.
- **Feedforward network:** dense layers of 256, 128, 64 and 32 units with dropout, on the flattened pixels.
- **Training:** cross-entropy loss with class weights. The learning rate is halved when validation balanced accuracy stops improving, and the weights of the best validation epoch are kept.
- **Batch normalization** was added after a first version of the CNN got stuck predicting a single class in one of three runs.

## Run it

```bash
git clone https://github.com/aliakhlaghiii/medical-image-classification
cd medical-image-classification
pip install -r requirements.txt

python prepare_data.py                      # downloads about 3.2 GB
python ff_image_classification.py --seed 42
python cnn_image_classification.py --seed 42
```

Without a GPU, one CNN run takes roughly half an hour to an hour. Exact scores can differ a little between machines.

| File | Purpose |
|---|---|
| `prepare_data.py` | Download, split by lesion, crop and resize |
| `load_split_dataset.py` | Load the image folders and compute class weights |
| `cnn_image_classification.py` | The CNN |
| `ff_image_classification.py` | The feedforward network |
| `training.py` | Training loop settings and test report, shared by both |
| `classification_eval.py` | Confusion matrix, recall, precision and ROC |
| `cnn_mnist_classification.py`, `ff_mnist_classification.py` | The same two kinds of network on MNIST digits, as a simpler starting point |

## Limitations

- The images are small and the networks are simple. Pretrained networks reach much higher scores on this dataset.
- The class weights, architecture and image size were not tuned systematically.
- The training data comes from two clinical sources, in Austria and Australia, so results on other patients and cameras may be worse.

## Credits

I wrote the original networks and evaluation code, first on MNIST and cats-vs-dogs images. The move to the ISIC data, the split by lesion, the batch normalization and the training runs were done with the help of Claude (Anthropic).

Data references:

- Codella N. et al. *Skin Lesion Analysis Toward Melanoma Detection 2018: A Challenge Hosted by the International Skin Imaging Collaboration (ISIC)*, 2018. [arXiv:1902.03368](https://arxiv.org/abs/1902.03368)
- Tschandl P., Rosendahl C., Kittler H. *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.* Sci. Data 5, 180161 (2018). [doi:10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161)
