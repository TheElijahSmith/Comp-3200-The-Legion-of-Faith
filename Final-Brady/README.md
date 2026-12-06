Project overview

The project implements a small convolutional entural network (CNN) inspired by AlexNet in the 2012 paper he wrote.

The goal was to recreate important deep-learning concepts froms cratch using Python and Numpy without relying on deep-learning frameworks

The network is trained to recognize handwritten digits from the MNIST dataset. It classifies images into ten categories, and each category is mean to represent digits 0-9

Network Architecture
Here is what the project code uses

Inpt 28 X 28 grayscale image
Convolution 1: 8 filters, each 3x3
Relu activation
Max pooling 2x2
convolution 2: 16 filter, each 3x3
Relu activation
Max pooling 2x2
Flatten: converts feature maps into 400 features
Dense layer: 64 nerons with Relu activation
Output layer: 10 neruons with softmax probabilities

Dataset
The project uses the MNIST handwritten digit dataset
the program downloads the dataset automatically if the files are not already present in the program. The project here, smaller subsets are used to make training practical on a personal computer 

training images 2000
testing images 500
image dimensions 28X28 pixels
number of classes 10

Training and Results
The network was trained for 3 epochs using a batch size of 32 and a learning rate of 0.01
The final test accuracy I got from this is 12.00% , it is low at the moment, but it is progress :D 
The trained model si saved as alexnet_model.npz so that its weights and biases can be loaded again without retraining

Relationship to the orginal paper
The original AlexNet architecure was designed for a much larger scale compared to this project. Since this project uses a much smaller architecture designed for the MNIST dataset and a personal computer. It does not reproduce every feature of the original AlexNet. Instead it demostrates several of it central ideas, particulary convolutional feature extraction, Relu activations, pooling, fully connected layers, and gradient-based learning.

Requirements
before running this program to not get errors you need a couple of things :D 
Python 3
Numpy 
Matplotlib

Once you have all of that to run the program you just need to paste this command into the console

py Final-Brady/alexnet_cnn.py

The program will download MNIST if it needs too, so don't worry about that :D .

Reference

Krizhevsky, Alex, Ilya Sutskever, and Geoffrey E. Hinton. "ImageNet Classification with Deep Convolutional Neural Networks." Advances in Neural Information Processing Systems, vol. 25, 2012.

https://proceedings.neurips.cc/paper_files/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf


