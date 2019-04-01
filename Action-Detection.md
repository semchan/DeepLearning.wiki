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
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable

__all__ = ['resnet50', 'resnet101','resnet152', 'resnet200']

# a,n,Epsilon,Beta
class VideoConv(nn.Module):
    def __init__(self, inplanes, planes, a=1, n=8,s=2,c_k=3,c_p=1):
        super(VideoConv, self).__init__()
#a=2,n= 8,s=2,c_k=3,c_p=1
        self.pool1 = nn.MaxPool3d(kernel_size=(a*n, 3, 3), stride=(a*n, s, s), padding=(0, 1, 1))
        self.conv1 = nn.Conv3d(inplanes, planes, kernel_size=(1, c_k, c_k), stride=(1,1,1), padding=(0, c_p, c_p), bias=False)
        self.bn1 = nn.BatchNorm3d(planes)

        self.pool2 = nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        self.conv2 = nn.Conv3d(inplanes, planes, kernel_size=(1, c_k, c_k), stride=(1,1,1), padding=(0, c_p, c_p), bias=False)
        self.bn2 = nn.BatchNorm3d(planes)
               
        self.relu = nn.ReLU(inplace=True)
        self.pool3 = nn.MaxPool3d(kernel_size=(2, 3, 3), stride=(2, 1, 1), padding=(0, 1, 1))
        self.num = n

    def forward(self, x):
        # slow=self.pool1(x)
        # slow=self.conv1(slow)
        # slow = self.bn1(slow)

        # fast=self.pool2(x)
        # fast=self.conv2(fast)
        # fast=self.bn2(fast)

        # x=torch.cat([fast,slow],0)


        out1 = []
        for i in range(0, self.num):
            out1[i]=self.pool1(x)
            out1[i]=self.conv1(out1[i])
            out1[i]=self.bn1(out1[i])
        out1=out1[0]
        for i in range(1,self.num-1):
            out1 = torch.cat([out1,out1[i]],0)

        out2=self.pool2(x)
        out2 = self.conv2(out2)
        out2 = self.bn2(out2)

        out = torch.cat([out1,out2],0)
        out = self.pool3(out)
        out = self.relu(out)

        return out

class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, downsample=None, stride_b=1):
        super(Bottleneck, self).__init__()
        if stride_b == 1:
            self.conv_layer1 =self._make_layer_video_conv(inplanes,planes,a=1, n=8,s=2,c_k=1,c_p=0)
            self.bn_layer1 = nn.BatchNorm3d(planes)
        elif stride_b == 2:
            self.conv_layer1 =self._make_layer_video_conv(inplanes,planes,a=1, n=8,s=2,c_k=1,c_p=0)
            self.bn_layer1 = nn.BatchNorm3d(planes)
        else:
            raise ValueError("Unsupported head_conv!")

        self.conv_layer2 = self._make_layer_video_conv(inplanes,planes,a=1, n=8,s=2,c_k=3,c_p=1)
        self.bn_layer2 = nn.BatchNorm3d(planes)
        self.conv_layer3 = self._make_layer_video_conv(inplanes,planes,a=1, n=8,s=2,c_k=1,c_p=0)
        self.bn_layer3 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        residual = x
        out = self.conv_layer1(x)
        out = self.bn_layer1(out)
        out = self.relu(out)
        out = self.conv_layer2(out)
        out = self.bn_layer2(out)
        out = self.relu(out)
        out = self.conv_layer3(out)
        out = self.bn_layer3(out)
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        out = self.relu(out)
        return out


    def _make_layer_video_conv(self,inplanes,planes,a=1, n=8,s=2,c_k=3,c_p=1):
        layers = []
        layers.append(VideoConv(inplanes, planes, a, n,s,c_k,c_p))
        return nn.Sequential(*layers)

class VideNet(nn.Module):
    def __init__(self,block=Bottleneck, layers=[3, 4, 6, 3], class_num=10, dropout=0.5 ):
        super(VideNet, self).__init__()
        self.video_conv1 = nn.Sequential(VideoConv(3, 8, 2, 8,2,3,1))
        self.fast_inplanes = 8
        self.res2 = self._make_layer_video(block,64,layers[0],stride_b=1)
        self.res3 = self._make_layer_video(block,128,layers[0], stride_b=1)
        self.res4 = self._make_layer_video(block,256,layers[0], stride_b=1)
        self.res5 = self._make_layer_video(block,512,layers[0], stride_b=1)
        self.dp = nn.Dropout(dropout)
        self.fc = nn.Linear(self.fast_inplanes+2048, class_num, bias=False)

    def forward(self, input):
        print(input)
        x = self.video_conv1(input)
        print(x)
        x = self.maxpool(x)
        print(x)
        x = self.res2(x)
        print(x)
        x = self.res3(x)
        print(x)
        x = self.res4(x)
        print(x)
        x = self.res5(x)
        print(x)
        x = self.dp(x)
        print(x)
        x = self.fc(x)
        print(x)
        return x



    def _make_layer_video(self, block, planes, blocks, stride_b=1):
        downsample = None
        if stride_b !=1 or self.fast_inplanes != planes * block.expansion:
            downsample = nn.Sequential(block(self.fast_inplanes, planes,  stride_b=2),
            nn.BatchNorm3d(planes))
        layers = []
        layers.append(block(self.fast_inplanes, planes,downsample, stride_b=stride_b))
        self.fast_inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.fast_inplanes, planes,stride_b=stride_b))
        return nn.Sequential(*layers)








########START, for only one Channel####################################

class Bottleneck1(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, head_conv=1):
        super(Bottleneck1, self).__init__()
        if head_conv == 1:
            self.conv1 = nn.Conv3d(inplanes, planes, kernel_size=1, bias=False)
            self.bn1 = nn.BatchNorm3d(planes)
        elif head_conv == 3:
            self.conv1 = nn.Conv3d(inplanes, planes, kernel_size=(3, 1, 1), bias=False, padding=(1, 0, 0))
            self.bn1 = nn.BatchNorm3d(planes)
        else:
            raise ValueError("Unsupported head_conv!")
        self.conv2 = nn.Conv3d(planes, planes, kernel_size=(1, 3, 3), stride=(1,stride,stride), padding=(0, 1, 1), bias=False)
        self.bn2 = nn.BatchNorm3d(planes)
        self.conv3 = nn.Conv3d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm3d(planes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        out = self.relu(out)

        return out


class SlowFast1(nn.Module):
    def __init__(self, block=Bottleneck1, layers=[3, 4, 6, 3], class_num=10, dropout=0.5 ):
        super(SlowFast1, self).__init__()

        self.fast_inplanes = 8
        self.fast_conv1 = nn.Conv3d(3, 8, kernel_size=(5, 7, 7), stride=(1, 2, 2), padding=(2, 3, 3), bias=False)
        self.fast_bn1 = nn.BatchNorm3d(8)
        self.fast_relu = nn.ReLU(inplace=True)
        self.fast_maxpool = nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        self.fast_res2 = self._make_layer_fast(block, 8, layers[0], head_conv=3)
        self.fast_res3 = self._make_layer_fast(block, 16, layers[1], stride=2, head_conv=3)
        self.fast_res4 = self._make_layer_fast(block, 32, layers[2], stride=2, head_conv=3)
        self.fast_res5 = self._make_layer_fast(block, 64, layers[3], stride=2, head_conv=3)
        
        # self.lateral_p1 = nn.Conv3d(8, 8*2, kernel_size=(5, 1, 1), stride=(8, 1 ,1), bias=False, padding=(2, 0, 0))
        # self.lateral_res2 = nn.Conv3d(32,32*2, kernel_size=(5, 1, 1), stride=(8, 1 ,1), bias=False, padding=(2, 0, 0))
        # self.lateral_res3 = nn.Conv3d(64,64*2, kernel_size=(5, 1, 1), stride=(8, 1 ,1), bias=False, padding=(2, 0, 0))
        # self.lateral_res4 = nn.Conv3d(128,128*2, kernel_size=(5, 1, 1), stride=(8, 1 ,1), bias=False, padding=(2, 0, 0))

        # self.slow_inplanes = 64+64//8*2
        # self.slow_conv1 = nn.Conv3d(3, 64, kernel_size=(1, 7, 7), stride=(1, 2, 2), padding=(0, 3, 3), bias=False)
        # self.slow_bn1 = nn.BatchNorm3d(64)
        # self.slow_relu = nn.ReLU(inplace=True)
        # self.slow_maxpool = nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        # self.slow_res2 = self._make_layer_slow(block, 64, layers[0], head_conv=1)
        # self.slow_res3 = self._make_layer_slow(block, 128, layers[1], stride=2, head_conv=1)
        # self.slow_res4 = self._make_layer_slow(block, 256, layers[2], stride=2, head_conv=3)
        # self.slow_res5 = self._make_layer_slow(block, 512, layers[3], stride=2, head_conv=3)
        self.dp = nn.Dropout(dropout)
        self.fc = nn.Linear(self.fast_inplanes, class_num, bias=False)
    def forward(self, input):
        fast = self.FastPath(input[:, :, ::2, :, :])
        #slow = self.SlowPath(input[:, :, ::16, :, :], lateral)
        #x = torch.cat([slow, fast], dim=1)
        x = self.dp(fast)
        x = self.fc(x)
        return x


    def FastPath(self, input):
        #lateral = []
        x = self.fast_conv1(input)
        x = self.fast_bn1(x)
        x = self.fast_relu(x)
        pool1 = self.fast_maxpool(x)
        #lateral_p = self.lateral_p1(pool1)
        #lateral.append(lateral_p)

        res2 = self.fast_res2(pool1)
        # lateral_res2 = self.lateral_res2(res2)
        # lateral.append(lateral_res2)
        
        res3 = self.fast_res3(res2)
        #  lateral_res3 = self.lateral_res3(res3)
        #  lateral.append(lateral_res3)

        res4 = self.fast_res4(res3)
        # lateral_res4 = self.lateral_res4(res4)
        # lateral.append(lateral_res4)

        res5 = self.fast_res5(res4)
        x = nn.AdaptiveAvgPool3d(1)(res5)
        x = x.view(-1, x.size(1))

        return x#, lateral

    def _make_layer_fast(self, block, planes, blocks, stride=1, head_conv=1):
        downsample = None
        if stride != 1 or self.fast_inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv3d(
                    self.fast_inplanes,
                    planes * block.expansion,
                    kernel_size=1,
                    stride=(1,stride,stride),
                    bias=False), nn.BatchNorm3d(planes * block.expansion))

        layers = []
        layers.append(block(self.fast_inplanes, planes, stride, downsample, head_conv=head_conv))
        self.fast_inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.fast_inplanes, planes, head_conv=head_conv))
        return nn.Sequential(*layers)

    def _make_layer_slow(self, block, planes, blocks, stride=1, head_conv=1):
        downsample = None
        if stride != 1 or self.slow_inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv3d(
                    self.slow_inplanes,
                    planes * block.expansion,
                    kernel_size=1,
                    stride=(1,stride,stride),
                    bias=False), nn.BatchNorm3d(planes * block.expansion))

        layers = []
        layers.append(block(self.slow_inplanes, planes, stride, downsample, head_conv=head_conv))
        self.slow_inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.slow_inplanes, planes, head_conv=head_conv))
  
        self.slow_inplanes = planes * block.expansion + planes * block.expansion//8*2
        return nn.Sequential(*layers)



