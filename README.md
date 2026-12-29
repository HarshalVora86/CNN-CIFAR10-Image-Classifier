# CNN from Scratch: CIFAR-10 Image Classifier

**Project A** of the Deep Learning practical (PR 3), Red & White Skill Education.

Image classification on CIFAR-10, from LeNet-5 and a custom CNN to transfer learning with MobileNetV2.

## Dataset
[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), loaded with `keras.datasets.cifar10`:
- 60,000 colour images of size 32×32×3
- 50,000 training and 10,000 test images
- 10 classes: Airplane, Automobile, Bird, Cat, Deer, Dog, Frog, Horse, Ship, Truck

## Results

| Model | Augmentation | Transfer learning | Test accuracy |
|---|---|---|---|
| LeNet-5 | None | No | 53.86% |
| Custom CNN | None | No | 79.49% |
| Custom CNN | ImageDataGenerator | No | 84.74% |
| Custom CNN | Keras layers | No | 76.49% |
| MobileNetV2 | None | Feature extraction | 85.39% |
| MobileNetV2 | None | Fine-tuned | **86.61%** |

## Topics covered

### CNN basics
A CNN keeps the 2D layout of an image and shares filter weights across positions. The notebook covers manual convolution, VALID and SAME padding, strides, pooling and Flatten.

![Sample images from each class](Screenshots/a1_samples.png)
*Sample images from each class*

![Pixel distribution before normalisation](Screenshots/a1_hist_before.png)
*Pixel distribution before normalisation*

![Pixel distribution after normalisation](Screenshots/a1_hist_after.png)
*Pixel distribution after normalisation*

![Edge detection by manual convolution](Screenshots/a2_convolution.png)
*Edge detection by manual convolution*

![Zero-padded image](Screenshots/a2_padding.png)
*Zero-padded image*

![Feature maps from an untrained Conv2D layer](Screenshots/a2_feature_maps.png)
*Feature maps from an untrained Conv2D layer*

![Feature maps before pooling](Screenshots/a3_before.png)
*Feature maps before pooling*

![Feature maps after MaxPooling](Screenshots/a3_maxpool.png)
*Feature maps after MaxPooling*

![Feature maps after AveragePooling](Screenshots/a3_avgpool.png)
*Feature maps after AveragePooling*

### LeNet-5 and custom CNN
LeNet-5 (62,006 parameters) uses tanh and average pooling. The custom CNN (175,018 parameters) uses ReLU, max pooling and global average pooling.

### Backpropagation
Gradients flow backwards through the dense and convolution layers. MaxPooling passes the gradient only to the maximum position, while AveragePooling divides it equally. Training used Adam, EarlyStopping and ReduceLROnPlateau.

![Custom CNN training curves](Screenshots/a4_curves.png)
*Custom CNN training curves*

![Confusion matrix](Screenshots/a4_confusion.png)
*Confusion matrix*

![Misclassified test images](Screenshots/a4_misclassified.png)
*Misclassified test images*

The most confused pairs were Cat/Dog (311), Automobile/Truck (120) and Bird/Deer (111).

### Data augmentation
`ImageDataGenerator` raised accuracy from 79.49% to 84.74%. The Keras augmentation layers, which used different settings, reached 76.49%.

![Random transformations of one image](Screenshots/a5_augmented.png)
*Random transformations of one image*

![With and without augmentation](Screenshots/a5_comparison.png)
*With and without augmentation*

### Transfer learning
MobileNetV2 (ImageNet weights) was used for feature extraction, then its top 30 layers were fine-tuned at a learning rate of 1e-5.

![Feature extraction followed by fine-tuning](Screenshots/a6_finetune.png)
*Feature extraction followed by fine-tuning*

### Residual connections
A residual block adds a shortcut around convolution layers, so gradients can flow more easily in deep networks. It is built with the Keras Functional API (the block is demonstrated, not trained).

## Video explanation
[Watch the video explanation](https://youtu.be/your-video-link)

## Tools
Python, TensorFlow/Keras, NumPy, Pandas, Matplotlib, SciPy, scikit-learn, Google Colab

## How to run
```bash
git clone https://github.com/HarshalVora86/CNN-CIFAR10-Image-Classifier.git
cd CNN-CIFAR10-Image-Classifier
pip install -r requirements.txt
mkdir plots
jupyter notebook
```
Open `CNN_CIFAR10_Image_Classifier.ipynb` and run all cells. A GPU is recommended.

## Author
**Harshal Vora**
- GitHub: [HarshalVora86](https://github.com/HarshalVora86)
- LinkedIn: [harshal-vora-344601251](https://www.linkedin.com/in/harshal-vora-344601251/)
- Repository: [CNN-CIFAR10-Image-Classifier](https://github.com/HarshalVora86/CNN-CIFAR10-Image-Classifier)
