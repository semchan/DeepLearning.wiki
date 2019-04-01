drawing:<br />
https://github.com/HarisIqbal88/PlotNeuralNet<br />
open source <br />
# c3d:<br />
https://github.com/facebook/C3D <br />
https://github.com/hx173149/C3D-tensorflow <br />
https://github.com/jfzhang95/pytorch-video-recognition.git<br />
https://github.com/axon-research/c3d-keras <br />
# p3d<br />
https://github.com/ZhaofanQiu/pseudo-3d-residual-networks<br />
https://github.com/feiyin0719/p3d_tf<br />
https://github.com/jfzhang95/pytorch-video-recognition<br />

# how to install pythorch?<br />
pip install tensorboardX<br />
pip install tqdm<br />
pip install -U scikit-learn<br />
pip install pylint<br />
pip install torch torchvision<br />

# others<br />
https://www.jianshu.com/p/a4cc71126796

https://github.com/jinwchoi/awesome-action-recognition

https://github.com/wizyoung/SST-Tensorflow

https://github.com/vkalogeiton/caffe/tree/act-detector

https://github.com/chuckcho/video-caffe
build command:
git clone https://github.com/chuckcho/video-caffe.git

LSTM:

https://github.com/MRzzm/action-recognition-models-pytorch

cd video-caffe

** add below info into the "CMakeLists.txt"
** * SET( CMAKE_CXX_FLAGS "-std=c++11 -O3") 

mkdir build& cd build

cmake ..

make all -j8

make install

make runtest




















def resnet50(**kwargs):
    """Constructs a ResNet-50 model.
    """
    model = VideNet(Bottleneck, [3, 4, 6, 3], **kwargs)
    
    #model = SlowFast1(Bottleneck1, [3, 4, 6, 3], **kwargs)
    return model


def resnet101(**kwargs):
    """Constructs a ResNet-101 model.
    """
    #model = VideNet(Bottleneck, [3, 4, 23, 3], **kwargs)
    model = SlowFast1(Bottleneck1, [3, 4, 23, 3], **kwargs)
    return model


def resnet152(**kwargs):
    """Constructs a ResNet-101 model.
    """
    #model = VideNet(Bottleneck, [3, 8, 36, 3], **kwargs)
    model = SlowFast1(Bottleneck1, [3, 8, 36, 3], **kwargs)
    return model


def resnet200(**kwargs):
    """Constructs a ResNet-101 model.
    """
    #model = VideNet(Bottleneck, [3, 24, 36, 3], **kwargs)
    model = SlowFast1(Bottleneck1, [3, 24, 36, 3], **kwargs)
    return model

if __name__ == "__main__":
    num_classes = 101
    input_tensor = torch.autograd.Variable(torch.rand(1, 3, 64, 224, 224))
    model = resnet50(class_num=num_classes)
    output = model(input_tensor)
    print(output.size())
