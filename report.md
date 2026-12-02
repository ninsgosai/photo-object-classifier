# Photo Object Classifier

This report is an AI-assisted reference. It is not a claim that a course plagiarism or AI restriction is satisfied.

## 1. Introduction

The task is to classify 32×32 color images into one of ten object categories. CIFAR-10 contains 60,000 images: 50,000 for training and 10,000 for testing. The ten classes are mutually exclusive, so each image has one integer label. This project implements the classifiers in PyTorch, selects CUDA automatically when it is available, and otherwise trains on the CPU. Random seed 42 fixes the train/validation split and the initial weights.

The comparison has four runs. A shallow baseline is trained once without augmentation and once with it. A deeper mini-VGG network is trained with augmentation. A ResNet-18 pretrained on ImageNet is fine-tuned on images resized to 224×224. Model selection uses a 5,000-image validation split. The official test set is used only for the final numbers.

## 2. Why these architectures

A convolutional layer is the right first operation because nearby pixels in a photograph are related. A 3×3 kernel looks at a pixel and its neighborhood, and the same kernel is reused at every location. That sharing is what makes a CNN practical on images: the layer does not learn a separate weight for every pixel.

The baseline follows the required stack. A 3×3 convolution expands the 3 input channels to 32 feature maps, with padding 1 so the map stays 32×32. ReLU then sets negative responses to zero. A 2×2 max pool keeps the strongest response in each neighborhood and halves the spatial size to 16×16. A second convolution produces 64 maps, and a second pool reduces them to 8×8. Flattening gives 64 × 8 × 8 = 4,096 features. A fully connected layer of 128 units, dropout with probability 0.5, and a linear layer of 10 units complete the network. This model is small and easy to inspect. Its weakness is that two convolutional layers have a limited receptive field and no normalization between them, so the features can drift in scale during training.

The advanced network is a small VGG-style model with four blocks and channel widths 32, 64, 128, and 256. Each block has two 3×3 convolutions, batch normalization, and ReLU, followed by 2×2 max pooling. Four pooling stages reduce 32×32 to 2×2. Global average pooling then replaces each 2×2 map by its mean, so the classifier receives 256 numbers rather than a flattened volume of several thousand. Dropout is light inside the later blocks and 0.5 before the final linear layer. The extra depth lets the network combine edges into parts and parts into objects. Batch normalization keeps each channel on a stable scale, which is especially useful when many convolutions are stacked. Global average pooling also reduces the parameter count of the classifier, which matters because CIFAR-10 has only 45,000 images available for fitting.

ResNet-18 is the transfer-learning model. It was trained on ImageNet, so its early filters already respond to edges, colors, and simple textures. The original 1,000-way fully connected layer is replaced by a 10-way layer. Every ResNet parameter is then fine-tuned, which is 11,181,642 trainable parameters. The data loader still yields 32×32 images. The ResNet module upsamples each batch to 224×224 on the training device, because that is the spatial size the pretrained stem expects. Doing the resize in the model keeps the CPU loader cheap and does not change the other two networks, which stay at 32×32. ResNet uses ImageNet channel means and standard deviations. The CIFAR models use the CIFAR-10 channel statistics (0.4914, 0.4822, 0.4465) and (0.2470, 0.2435, 0.2616).

## 3. Layers and the loss

Convolution computes a local weighted sum. With padding 1 and stride 1, a 3×3 kernel does not shrink the map, so pooling is the operation that controls resolution. Max pooling with a 2×2 window and stride 2 keeps the largest activation in each window. It adds a small amount of translation tolerance and cuts the spatial cost by four.

Batch normalization, used in the advanced model, standardizes each channel inside the mini-batch and then applies a learned scale and shift. During evaluation it uses the running mean and variance collected in training. This reduces the internal shift that would otherwise force later layers to chase a moving input distribution.

Dropout randomly zeros activations during training. The baseline drops units in the 128-dimensional layer with probability 0.5. The advanced model uses channel dropout after the later pooling stages and ordinary dropout before the classifier. At test time dropout is disabled, so the full network is used. Dropout and weight decay are both regularizers. They do different jobs: dropout changes which units co-adapt, while weight decay pulls the weights toward zero.

The training loss is cross-entropy. The network outputs ten logits, not probabilities. `CrossEntropyLoss` applies log-softmax internally and compares the result with the integer class label, so the labels are not one-hot encoded in this project. For a correct class \(y\) and logits \(z\),

\[
\mathcal{L} = -\log \frac{\exp(z_y)}{\sum_{k=1}^{10} \exp(z_k)}.
\]

The gradient is largest when the model assigns low probability to the true class. Accuracy is reported separately because a lower loss does not always mean a higher accuracy once the model is already confident.

## 4. Training method

The optimizer is Adam with learning rate 0.001 and weight decay \(10^{-4}\). Adam keeps a running estimate of the first and second moments of the gradient, which is a reasonable default when the loss surface of a CNN is not well scaled. The same optimizer settings are used for all four runs, including ResNet-18, so the comparison is not confused by a different learning rate for the pretrained model. A high learning rate can move pretrained filters more than is useful. That risk is part of the result, not something hidden by a special ResNet schedule.

`ReduceLROnPlateau` multiplies the learning rate by 0.5 when the validation loss has not improved for 5 epochs. Early stopping is separate and watches validation accuracy, with patience 15. The best weights, measured by validation accuracy, are written to `outputs/best_model.pth` and restored before the test set is touched. Training stops at 50 epochs if accuracy is still improving.

The batch size is 64. On the 45,000 training images that is 704 steps per epoch, and the last step contains 8 images. The validation loader has 5,000 images and the test loader has the official 10,000. Only the training loader shuffles, and only the training transform applies augmentation: a horizontal flip, a rotation of at most 15 degrees, a random crop after 4 pixels of padding, and a mild color jitter. Validation and test images are converted to tensors and normalized, and nothing else.

The recorded run used an NVIDIA GeForce RTX 3050 Laptop GPU through CUDA. Seed 42 fixes the train/validation split and the initial weights. Augmentation is still random, so a second run is not bitwise identical.

## 5. What the exploratory plots show

The 10×10 grid in `outputs/sample_images_grid.png` shows how little detail a 32×32 image contains. Animals of different classes can share a pose, and vehicles can share a background. The pixel histogram is broad rather than concentrated at a few gray levels, which is why per-channel normalization is used before the first convolution. The class chart confirms that the seeded split does not throw the categories out of balance. CIFAR-10 itself is balanced at 5,000 training images per class, and the 45,000/5,000 split stays close to that ratio. Accuracy is therefore a fair headline metric. A model cannot look strong by ignoring a rare class.

## 6. Results

The curves in `outputs/loss_accuracy_curves.png` and the table in `outputs/experiment_results.csv` are the measured record. The advanced model, which is the main checkpoint, reached a best validation accuracy of 89.08% at epoch 47. Its test accuracy is 88.40%, and the test loss on the restored checkpoint is 0.3552. Training that run took 35.76 minutes. The 80% test-accuracy target was met.

| Experiment | Augmentation | Test accuracy | Best validation accuracy | Time (min) |
| --- | --- | --- | --- | --- |
| Baseline CNN | no | 75.19% | 76.30% | 13.03 |
| Baseline CNN | yes | 76.33% | 77.44% | 31.78 |
| Advanced CNN | yes | 88.40% | 89.08% | 35.76 |
| ResNet-18 | yes | 94.36% | 95.64% | 534.88 |

Parameter counts are 545,098 for the baseline, 1,175,786 for the advanced CNN, and 11,181,642 for ResNet-18. The baseline spends most of its parameters in the fully connected layer of 4,096 × 128 weights. The advanced model avoids that cost with global average pooling, so added depth does not imply a huge classifier. ResNet-18 has many more parameters because it is a full ImageNet architecture, even after the final layer is reduced to 10 outputs.

## 7. Baseline, advanced model, and transfer learning

The unaugmented baseline is the run that overfits. It stopped at epoch 48, with the best validation accuracy of 76.30% at epoch 33. By the late epochs the training accuracy was about 95.8% while validation accuracy stayed near 76%. The validation loss rose after the early epochs, which is the usual sign that the network is memorizing the 45,000 unaugmented images. The test accuracy of that checkpoint is 75.19%.

Adding flip, rotation, crop, and color jitter does not add labels. It asks the same model to treat a shifted or mirrored copy as the same class. That baseline ran all 50 epochs. Training accuracy stayed near 70%, below the validation accuracy of 77.44%, because the augmented training batches are harder than the clean validation images. The test accuracy rose only to 76.33%. Augmentation removed the overfitting gap, but two convolutional layers still do not have enough capacity to separate the harder classes. The small test-set gain is real, and it is not a large one.

The advanced model is the capacity increase that the baseline needs. Two convolutions per stage, growing channels, and batch normalization support a deeper stack on a 32×32 input. Dropout and weight decay remain. On this run the training accuracy finished near 86.8% and the validation accuracy near 89%, so the curves do not show a widening overfit gap. Validation loss stayed below training loss for the whole run, which is expected when only the training set is augmented. The learning rate stayed at 0.001 until epoch 39, then the plateau rule cut it to 0.0005. The best validation point is epoch 47, at 89.08%, and that is the checkpoint in `best_model.pth`. The test accuracy is 88.40%.

ResNet-18 starts from a stronger set of filters, but the input has been enlarged from 32×32. Upscaling does not create new detail. It only gives the pretrained stem the spatial size it was built for. Fine-tuning every layer with Adam at 0.001 lets the network adapt, and it can also wash out useful ImageNet filters if the steps are too large. The plateau scheduler is the guard for that case: when validation loss stops improving for five epochs, the learning rate is halved. The ResNet row in the table is a comparison of transfer under the same training rules, not a claim that 0.001 is the best fine-tuning rate. The best validation accuracy is 95.64% at epoch 42. The test accuracy of that checkpoint is 94.36%. The run took 534.88 minutes. Those three numbers are the `resnet18_transfer` row in `outputs/experiment_results.csv`. The figures, `results.json`, `training_history.csv`, and `best_model.pth` remain the advanced CNN. The ResNet command recorded the comparison row and did not replace that checkpoint.

## 8. Error analysis

The test confusion matrix is `outputs/confusion_matrix.png`. Diagonal cells are correct predictions. Off-diagonal cells are the confusions that matter. Per-class accuracy in `outputs/per_class_accuracy.png` is the recall of each class: the fraction of true images of that class that were labeled correctly. Precision, recall, and F1 for every class are stored in `outputs/results.json`.

On this test set the largest off-diagonal entry is cat predicted as dog, with 93 images. The reverse mistake, dog predicted as cat, accounts for 78 images. Cat predicted as frog is next, with 76 images. Automobile predicted as truck accounts for 41 images, and ship predicted as airplane accounts for 46. Cat is the weakest class, with recall 71.4%. Frog is the strongest, with recall 96.2%. The misclassified grid shows the corresponding failures at the original resolution. Many of those mistakes are ambiguous even to a person looking at a 32×32 crop: a dog and a cat can share a silhouette, and a truck and a car can share a road background. Those errors are a limit of the input, not only of the optimizer.

Grad-CAM is implemented with PyTorch hooks on the final convolutional layer of the advanced model. No external Grad-CAM library is used. The class score is differentiated with respect to the feature maps, the gradients are averaged over space to get one weight per channel, and the weighted maps are summed and passed through ReLU. `outputs/gradcam_examples.png` shows one test image from each class beside that overlay. A useful map concentrates on the object. A map that lights up the background, or only a corner of the frame, explains a confident mistake better than the logit alone. The first-layer filter sheet is a different check: those 3×3 kernels should contain oriented edges and color contrasts. The feature maps under them show where those kernels fire on one test image.

## 9. Overfitting, underfitting, and the training choices

Overfitting showed up on the unaugmented baseline. Training accuracy climbed to about 95.8% while validation accuracy stayed near 76%, and the validation loss rose after the early epochs. Early stopping ended that run at epoch 48 and kept the epoch-33 checkpoint. The augmented baseline did not show that split: training accuracy stayed near 70% and validation accuracy near 77% through epoch 50. Both numbers are modest, so the shallow network is underfitting the animal classes rather than memorizing the training set. The advanced model is the case in between. Training accuracy ended near 86.8% and validation accuracy near 89%, with validation loss still below training loss at epoch 50. The history file records the loss, the accuracy, the learning rate, and the wall time of each epoch.

Augmentation is the most direct defense against overfitting on a 45,000-image set. It is applied only to training, so the validation accuracy remains an honest estimate. On the baseline it closed the train/validation gap and added about one percentage point of test accuracy, from 75.19% to 76.33%. Batch normalization is a training stabilizer rather than a regularizer, although the noise of the batch statistics has a small regularizing effect. Dropout is the explicit co-adaptation penalty, and it is stronger in the classifier than in the early convolutions because early maps are still generic. The learning-rate schedule never increases the rate. On the advanced run it kept 0.001 until epoch 39, then cut it to 0.0005 after the validation loss plateaued. Model complexity has to be judged against the data. The advanced CNN adds depth where the baseline is thin, then removes parameters with global average pooling, and that change is worth about twelve points of test accuracy. ResNet-18 is the complex end of the comparison. Its value depends on whether pretrained filters survive fine-tuning, which the test accuracy in the table answers for this split.

## 10. Improvements

Several changes are natural once the four required runs are on record. A lower learning rate for ResNet-18, or a short frozen-backbone stage before full fine-tuning, would test whether 0.001 is too aggressive for ImageNet weights. Label smoothing and a cosine schedule are reasonable next optimizers, but they were not part of this comparison. Cutout or a stronger crop policy could help the animal classes that the confusion matrix mixes. A CIFAR-sized residual network, trained at 32×32 rather than upscaled to 224×224, would show how much of the ResNet gain is the architecture and how much is the pretrained initialization. More epochs help only while validation accuracy is still moving. After the early-stopping rule has fired, more epochs without a change in regularization would fit the training set harder and not the test set.

The figures and `outputs/results.json` describe the restored advanced checkpoint. The ResNet-18 row is written to `outputs/experiment_results.csv` by the same training script. Test metrics use the restored best checkpoint, not the last epoch.

## 11. Conclusion

The project implements a required two-layer baseline and a four-block CNN with batch normalization, dropout, and global average pooling, then fine-tunes ResNet-18 under the same Adam schedule. Augmentation is restricted to the training split. Validation accuracy chooses the checkpoint, and the official 10,000-image test set is used once, for the final metrics, the confusion matrix, and Grad-CAM. The measured test accuracy of the advanced model is 88.40%, above the 80% target. The full comparison, including training time, is in `outputs/experiment_results.csv`.
