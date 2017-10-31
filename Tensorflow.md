Tensorflow install on ubuntu:[https://www.leiphone.com/news/201606/ORlQ7uK3TIW8xVGF.html](https://www.leiphone.com/news/201606/ORlQ7uK3TIW8xVGF.html)

http://blog.csdn.net/class_brick/article/details/72934068

https://yq.aliyun.com/articles/176252

step by step for tensorflow: http://www.tensorfly.cn/tfdoc/get_started/os_setup.html

http://blog.csdn.net/jdbc/article/details/52402302


ImportError: No module named examples.tutorials.mnist 








Traceback (most recent call last):
   File "nearest_neighbor.py", line 14, in <module>
     from tensorflow.examples.tutorials.mnist import input_data

ImportError: No module named examples.tutorials.mnist

安装的tensorflow升级版本后就OK了,     0.8.0 -> 0.9.0 




sudo pip install --upgrade https://storage.googleapis.com/tensorflow/linux/cpu/tensorflow-0.9.0rc0-cp27-none-linux_x86_64.whl 


sudo  pip install --upgrade https://storage.googleapis.com/tensorflow/linux/cpu/protobuf-3.0.0b2.post2-cp27-none-linux_x86_64.whl

How to use tensorboard?  
https://my.oschina.net/yilian/blog/661900  

pip install --upgrade tensorflow-gpu