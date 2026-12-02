# Photo Object Classifier

This project trains convolutional neural networks on CIFAR-10 with PyTorch. It compares a shallow baseline, a mini-VGG network, and a fine-tuned ImageNet ResNet-18. Training uses the GPU when CUDA is available and otherwise uses the CPU.

## Setup

Use Python 3.10 or newer. From this folder:

```bash
pip install -r requirements.txt
```

## Dataset

CIFAR-10 has 60,000 color images at 32×32 resolution and 10 classes. The script loads it with `torchvision.datasets.CIFAR10(..., download=True)`. The files are stored in `~/.cache/cifar10`, not in this project folder. Do not copy the dataset into the submission.

The official split is 50,000 training images and 10,000 test images. The script keeps the test set untouched. It divides the 50,000 training images into 45,000 training and 5,000 validation images with random seed 42.

## Train

From this folder:

```bash
python train.py --model advanced --epochs 50
```

That command trains the advanced CNN with augmentation for up to 50 epochs, saves `outputs/best_model.pth` whenever validation accuracy improves, and writes the figures and `outputs/results.json`.

To run the full comparison (baseline without augmentation, baseline with augmentation, advanced CNN, and ResNet-18), use:

```bash
python train.py --model all --epochs 50
```

Useful options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--model` | `advanced` | `baseline`, `advanced`, `resnet18`, or `all` |
| `--epochs` | `50` | Maximum epochs |
| `--batch-size` | `64` | Mini-batch size |
| `--no-augment` | off | Disable training augmentation for a single model |
| `--seed` | `42` | Split and initialization seed |

## Evaluate and visualize

After training, from this folder:

```bash
jupyter notebook evaluate_visualize.ipynb
```

The notebook loads `outputs/best_model.pth`, evaluates the official test set, and refreshes the figures.

## Generated files

Training creates the `outputs/` folder.

| File | Contents |
| --- | --- |
| `outputs/sample_images_grid.png` | 10×10 grid, 10 training images from each class |
| `outputs/pixel_distribution.png` | Red, green, and blue pixel histograms |
| `outputs/class_balance.png` | Train and validation counts for each class |
| `outputs/loss_accuracy_curves.png` | Training and validation loss and accuracy |
| `outputs/confusion_matrix.png` | Test-set confusion matrix |
| `outputs/per_class_accuracy.png` | Test accuracy of each class |
| `outputs/filters_and_feature_maps.png` | First-layer filters and feature maps |
| `outputs/misclassified_images_grid.png` | Test mistakes with true and predicted labels |
| `outputs/gradcam_examples.png` | Original image and Grad-CAM overlay for 10 test images |
| `outputs/training_history.csv` | Epoch, losses, accuracies, learning rate, and epoch time |
| `outputs/experiment_results.csv` | Comparison of the training runs |
| `outputs/results.json` | Test accuracy, precision, recall, F1, and the confusion matrix |
| `outputs/best_model.pth` | Weights with the best validation accuracy |

`outputs/best_model.pth` from `--model advanced` or `--model all` is the advanced CNN. A single `--model resnet18` run replaces it with the ResNet-18 checkpoint.

## Sharing the checkpoint

`outputs/best_model.pth` in this folder is the advanced CNN (about 4.7 MB) and is included in the zip. The ResNet-18 run wrote its validation accuracy, test accuracy, and training time into `outputs/experiment_results.csv`. It did not replace `best_model.pth`. There is no Google Drive link.
