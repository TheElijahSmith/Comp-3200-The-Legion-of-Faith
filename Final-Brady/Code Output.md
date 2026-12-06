PS C:\Users\musta\OneDrive\Documents\GitHub\Comp-3200-The-Legion-of-Faith> py Final-Brady/alexnet_cnn.py
Already download: train-images-idx3-ubyte.gz
Already download: train-labels-idx1-ubyte.gz
Already download: t10k-images-idx3-ubyte.gz
Already download: t10k-labels-idx1-ubyte.gz

MNIST dataset loaded successfully!
Training images: (2000, 28, 28, 1)
Training labels: (2000,)
Testing mages: (500, 28, 28, 1)
Testing labels: (500,)
Minimum pixel value: 0.0
Maximum pixel value: 1.0

Convolution test:
Input shape: (2, 28, 28, 1)
output shape: (2, 26, 26, 8)
Input gradient shape: (2, 28, 28, 1)
Filter gradient shape: (3, 3, 1, 8)
Bias gradient shape: (8,)

ReLU test:
ReLU output shape: (2, 26, 26, 8)

Max pooling test:
Pooling output shape: (2, 13, 13, 8)
Pooling input gradient shape: (2, 26, 26, 8)
Relu iinput gradient shapeL: (2, 26, 26, 8)

Part 3 tests completed!

Flattening test:
Original shape: (2, 13, 13, 8)
Flattened shape: (2, 1352)

Dense layer test:
Dense output shape: (2, 64)

Dense backward test:
Input gradient shape: (2, 13, 13, 8)
Weight gradient shape: (1352, 64)
Bias gradient shape: (64,)

Part 4 tests completed!

Softmax test:
Probability shape: (2, 10)
Probability sums: [1. 1.]

Cross-entropy test:
Loss: 2.364676
Gradient shape: (2, 10)

Part 5 tests completed!

Complete CNN test:
Prediction shape: (2, 10)
Predicted probabilities:
[[0.09713491 0.14695753 0.04600175 0.07373938 0.07794476 0.04340536
  0.09828744 0.08916916 0.09691741 0.23044218]
 [0.0810898  0.16529861 0.02020274 0.04767128 0.05245752 0.01786432
  0.0818527  0.06678553 0.07902431 0.38775313]]
Probability sums: [0.9999998 0.9999999]
Predicted digits: [9 9]
Actual digits: [1 8]

Part 6 tests completed!

Complete CNN backward test:
Loss: 2.2278056
Conv1 filters gradient shape: (3, 3, 1, 8)
Conv1 biases gradient shape: (8,)
Conv2 filters gradient shape: (3, 3, 8, 16)
Conv2 biases gradient shape: (16,)
Dense1 weights gradient shape: (400, 64)
Dense1 biases gradient shape: (64,)
Dense2 weights gradient shape: (64, 10)
Dense2 biases gradient shape: (10,)

Part 7 tests completed!

Starting CNN training!
Epoch 1/3 - Loss: 2.8128
Epoch 1/3 - Loss: 3.2779
Epoch 1/3 - Loss: 3.6595
Epoch 1/3 - Loss: 3.7466
Epoch 1/3 - Loss: 3.5037
Epoch 1/3 - Loss: 3.3361
Epoch 1/3 - Loss: 3.1863
Epoch 1/3 - Loss: 3.0761
Epoch 1/3 - Loss: 2.9925
Epoch 1/3 - Loss: 2.9266
Epoch 1/3 - Loss: 2.8702
Epoch 1/3 - Loss: 2.8219
Epoch 1/3 - Loss: 2.7821
Epoch 1/3 - Loss: 2.7491
Epoch 1/3 - Loss: 2.7191
Epoch 1/3 - Loss: 2.6928
Epoch 1/3 - Loss: 2.6704
Epoch 1/3 - Loss: 2.6498
Epoch 1/3 - Loss: 2.6311
Epoch 1/3 - Loss: 2.6148
Epoch 1/3 - Loss: 2.5995
Epoch 1/3 - Loss: 2.5871
Epoch 1/3 - Loss: 2.5749
Epoch 1/3 - Loss: 2.5634
Epoch 1/3 - Loss: 2.5529
Epoch 1/3 - Loss: 2.5431
Epoch 1/3 - Loss: 2.5340
Epoch 1/3 - Loss: 2.5256
Epoch 1/3 - Loss: 2.5180
Epoch 1/3 - Loss: 2.5106
Epoch 1/3 - Loss: 2.5037
Epoch 1/3 - Loss: 2.4972
Epoch 1/3 - Loss: 2.4911
Epoch 1/3 - Loss: 2.4856
Epoch 1/3 - Loss: 2.4801
Epoch 1/3 - Loss: 2.4753
Epoch 1/3 - Loss: 2.4699
Epoch 1/3 - Loss: 2.4654
Epoch 1/3 - Loss: 2.4612
Epoch 1/3 - Loss: 2.4579
Epoch 1/3 - Loss: 2.4540
Epoch 1/3 - Loss: 2.4507
Epoch 1/3 - Loss: 2.4471
Epoch 1/3 - Loss: 2.4437
Epoch 1/3 - Loss: 2.4405
Epoch 1/3 - Loss: 2.4373
Epoch 1/3 - Loss: 2.4342
Epoch 1/3 - Loss: 2.4312
Epoch 1/3 - Loss: 2.4277
Epoch 1/3 - Loss: 2.4250
Epoch 1/3 - Loss: 2.4231
Epoch 1/3 - Loss: 2.4206
Epoch 1/3 - Loss: 2.4183
Epoch 1/3 - Loss: 2.4161
Epoch 1/3 - Loss: 2.4135
Epoch 1/3 - Loss: 2.4117
Epoch 1/3 - Loss: 2.4095
Epoch 1/3 - Loss: 2.4078
Epoch 1/3 - Loss: 2.4055
Epoch 1/3 - Loss: 2.4035
Epoch 1/3 - Loss: 2.4016
Epoch 1/3 - Loss: 2.4005
Epoch 1/3 - Loss: 2.3997
Epoch 2/3 - Loss: 2.2840
Epoch 2/3 - Loss: 2.2773
Epoch 2/3 - Loss: 2.2872
Epoch 2/3 - Loss: 2.2882
Epoch 2/3 - Loss: 2.2854
Epoch 2/3 - Loss: 2.2866
Epoch 2/3 - Loss: 2.2878
Epoch 2/3 - Loss: 2.2944
Epoch 2/3 - Loss: 2.2935
Epoch 2/3 - Loss: 2.2916
Epoch 2/3 - Loss: 2.2922
Epoch 2/3 - Loss: 2.2931
Epoch 2/3 - Loss: 2.2934
Epoch 2/3 - Loss: 2.2923
Epoch 2/3 - Loss: 2.2923
Epoch 2/3 - Loss: 2.2930
Epoch 2/3 - Loss: 2.2926
Epoch 2/3 - Loss: 2.2938
Epoch 2/3 - Loss: 2.2935
Epoch 2/3 - Loss: 2.2932
Epoch 2/3 - Loss: 2.2922
Epoch 2/3 - Loss: 2.2922
Epoch 2/3 - Loss: 2.2920
Epoch 2/3 - Loss: 2.2924
Epoch 2/3 - Loss: 2.2931
Epoch 2/3 - Loss: 2.2924
Epoch 2/3 - Loss: 2.2920
Epoch 2/3 - Loss: 2.2921
Epoch 2/3 - Loss: 2.2920
Epoch 2/3 - Loss: 2.2920
Epoch 2/3 - Loss: 2.2917
Epoch 2/3 - Loss: 2.2941
Epoch 2/3 - Loss: 2.2942
Epoch 2/3 - Loss: 2.2943
Epoch 2/3 - Loss: 2.2941
Epoch 2/3 - Loss: 2.2940
Epoch 2/3 - Loss: 2.2929
Epoch 2/3 - Loss: 2.2927
Epoch 2/3 - Loss: 2.2955
Epoch 2/3 - Loss: 2.2956
Epoch 2/3 - Loss: 2.2958
Epoch 2/3 - Loss: 2.2959
Epoch 2/3 - Loss: 2.2959
Epoch 2/3 - Loss: 2.2962
Epoch 2/3 - Loss: 2.2962
Epoch 2/3 - Loss: 2.2959
Epoch 2/3 - Loss: 2.2957
Epoch 2/3 - Loss: 2.2954
Epoch 2/3 - Loss: 2.2965
Epoch 2/3 - Loss: 2.2964
Epoch 2/3 - Loss: 2.2965
Epoch 2/3 - Loss: 2.2961
Epoch 2/3 - Loss: 2.2963
Epoch 2/3 - Loss: 2.2965
Epoch 2/3 - Loss: 2.2962
Epoch 2/3 - Loss: 2.2960
Epoch 2/3 - Loss: 2.2961
Epoch 2/3 - Loss: 2.2963
Epoch 2/3 - Loss: 2.2964
Epoch 2/3 - Loss: 2.2960
Epoch 2/3 - Loss: 2.2970
Epoch 2/3 - Loss: 2.2970
Epoch 2/3 - Loss: 2.2971
Epoch 3/3 - Loss: 2.3014
Epoch 3/3 - Loss: 2.2977
Epoch 3/3 - Loss: 2.2961
Epoch 3/3 - Loss: 2.2978
Epoch 3/3 - Loss: 2.2983
Epoch 3/3 - Loss: 2.3011
Epoch 3/3 - Loss: 2.3008
Epoch 3/3 - Loss: 2.3007
Epoch 3/3 - Loss: 2.2997
Epoch 3/3 - Loss: 2.3005
Epoch 3/3 - Loss: 2.2999
Epoch 3/3 - Loss: 2.2984
Epoch 3/3 - Loss: 2.2973
Epoch 3/3 - Loss: 2.2968
Epoch 3/3 - Loss: 2.2938
Epoch 3/3 - Loss: 2.2946
Epoch 3/3 - Loss: 2.2955
Epoch 3/3 - Loss: 2.2957
Epoch 3/3 - Loss: 2.2947
Epoch 3/3 - Loss: 2.2916
Epoch 3/3 - Loss: 2.2908
Epoch 3/3 - Loss: 2.2914
Epoch 3/3 - Loss: 2.2909
Epoch 3/3 - Loss: 2.2904
Epoch 3/3 - Loss: 2.2909
Epoch 3/3 - Loss: 2.2872
Epoch 3/3 - Loss: 2.2865
Epoch 3/3 - Loss: 2.2871
Epoch 3/3 - Loss: 2.2880
Epoch 3/3 - Loss: 2.2881
Epoch 3/3 - Loss: 2.2882
Epoch 3/3 - Loss: 2.2899
Epoch 3/3 - Loss: 2.2900
Epoch 3/3 - Loss: 2.2900
Epoch 3/3 - Loss: 2.2899
Epoch 3/3 - Loss: 2.2897
Epoch 3/3 - Loss: 2.2910
Epoch 3/3 - Loss: 2.2913
Epoch 3/3 - Loss: 2.2910
Epoch 3/3 - Loss: 2.2910
Epoch 3/3 - Loss: 2.2910
Epoch 3/3 - Loss: 2.2910
Epoch 3/3 - Loss: 2.2913
Epoch 3/3 - Loss: 2.2912
Epoch 3/3 - Loss: 2.2906
Epoch 3/3 - Loss: 2.2911
Epoch 3/3 - Loss: 2.2909
Epoch 3/3 - Loss: 2.2911
Epoch 3/3 - Loss: 2.2910
Epoch 3/3 - Loss: 2.2913
Epoch 3/3 - Loss: 2.2911
Epoch 3/3 - Loss: 2.2907
Epoch 3/3 - Loss: 2.2911
Epoch 3/3 - Loss: 2.2911
Epoch 3/3 - Loss: 2.2912
Epoch 3/3 - Loss: 2.2917
Epoch 3/3 - Loss: 2.2914
Epoch 3/3 - Loss: 2.2917
Epoch 3/3 - Loss: 2.2916
Epoch 3/3 - Loss: 2.2918
Epoch 3/3 - Loss: 2.2920
Epoch 3/3 - Loss: 2.2923
Epoch 3/3 - Loss: 2.2923

Training completed!

Final Results:
Test accuracy: 12.00%

Sample predictions:
Actual digit: 8 | Predicted digit: 0
Actual digit: 8 | Predicted digit: 0
Actual digit: 5 | Predicted digit: 6
Actual digit: 8 | Predicted digit: 0
Actual digit: 5 | Predicted digit: 0
Actual digit: 7 | Predicted digit: 0
Actual digit: 2 | Predicted digit: 0
Actual digit: 6 | Predicted digit: 0
Actual digit: 3 | Predicted digit: 0
Actual digit: 2 | Predicted digit: 0

Part 8 completed!

Saving trained model...
Model saved to alexnet_model.npz

Loading trained model...
Model loaded from alexnet_model.npz
Loaded model accuracy: 12.00%