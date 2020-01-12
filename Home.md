Welcome to the DeepLearning wiki!
https://files.pythonhosted.org/packages/88/95/90e8c4c31cfc67248bf944ba42029295b77159982f532c5689bcfe4e9108/torch-1.3.1-cp36-cp36m-manylinux1_x86_64.whl

源码安装python3.6: https://blog.csdn.net/Carina_Cao/article/details/90210626

https://github.com/Xilinx

https://github.com/handong1587/handong1587.github.io

pytorch:

https://github.com/zergtant/pytorch-handbook


caffe: 

install: https://blog.csdn.net/yhaolpz/article/details/71375762
modify the Makefile:
CXXFLAGS += -pthread -fPIC $(COMMON_FLAGS) $(WARNINGS) -std=c++11
NVCCFLAGS += -D_FORCE_INLINES -ccbin=$(CXX) -Xcompiler -fPIC $(COMMON_FLAGS) -std=c++11
LINKFLAGS += -pthread -fPIC $(COMMON_FLAGS) $(WARNINGS) -std=c++11

training: http://blog.csdn.net/sinat_30071459/article/details/51679995

[Usefull Links](https://github.com/semchan/DeepLearning/wiki/Usefull-links)

https://github.com/changwoolee/lenet5_hls

hardware platform:

https://www.cnblogs.com/xuliangxing/p/7543977.html

https://blog.csdn.net/u013698770/article/details/54289764

yolo source code:

https://github.com/hgpvision/darknet/blob/b1d1e2adbbfd3c76540f496e033e5ef025ffb521/src/image.c

https://github.com/AlexeyAB/darknet#how-to-compile-on-windows
https://blog.csdn.net/timeflyhigh/article/details/52015152

yolo视频检测例子：
https://blog.csdn.net/weixin_35654926/article/details/76851318
https://blog.csdn.net/vvyuervv/article/details/77160262

https://github.com/liuwei16/Yolo-vs2013/tree/master/darknet_lgz

https://blog.csdn.net/xiaoye5606/article/details/62439298

https://handong1587.github.io/index.html

dataset:
http://deeplearning.net/datasets/

https://github.com//yoosan/video-understanding-dataset

https://github.com/jinwchoi/awesome-action-recognition

https://github.com/jbhuang0604/awesome-computer-vision

https://github.com/handong1587/handong1587.github.io/blob/master/_posts/deep_learning/2015-10-09-video-applications.md

https://tangzhenyu.github.io/deep_learning/2015/01/09/video-applications.html

Detecting events and key actors in multi-person videos

https://github.com/Ewenwan/MVision/tree/master/CNN/Action_Recognition

https://github.com/Microsoft/vscode

paper: https://blog.csdn.net/lvshu_yuan/article/details/80468425

Method	Model Size,M	FLOPS,G	Accuracy
ResNet-50	92.00		80.80%
P3D-A ResNet	98.00		83.70%
C3D			
R(2+1)D	33.30		
I3D			
G3D_O MBV3	4.66	4.52	77.05%
G3DP1D_A MBV3	4.69	4.30	78.57%
G3DP1D_B MBV3	4.69	4.30	77.70%
G3DP1D_M MBV3	4.72	4.49	77.63%
G2DP1D_O MBV3	4.36	3.91	69.37%
G2DP1D_A MBV3	4.36	3.91	80.19%
G2DP1D_B MBV3	4.36	3.91	79.97%
G2DP1D_M MBV3	4.39	3.90	79.57%
G2DP1D_A EB5			?
G2DP1D_B EB5			?
Method	Model Size,M	FLOPS,G	Accuracy
ResNet-50	92.00		80.80%
P3D-A ResNet	98.00		83.70%
C3D	78.41	640724172800.00	
R(2+1)D	33.30	670135549952.00	
R3D	33.23	654280556544.00	
I3D	12.39	136646451200.00	

