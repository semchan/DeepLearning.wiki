# 加载数据
我们需要导入 input_data.py 文件，使用 tensorflow.contrib.learn 中的 read_data_sets 来加载数据，代码如下:  
from tensorflow.examples.tutorials.mnist import input_data  
import tensorflow as tf  
#加载数据  
mnist = input_data.read_data_sets(FLAGS.data_dir, one_hot=True)  
其中，FLAGS.data_dir 是 MNIST 所在的路径，用户可以自己指定；one_hot 标记则是指一个长度为 n 的数组，只有一个元素是 1.0，其他元素是 0.0（例如，在 n 为 4 的情况下，标记 2对应的 one_hot 标记就是 0.0 0.0 1.0 0.0）。使用 one_hot 的直接原因是，我们使用 0～9 个类别的多分类的输出层是 softmax 层，它的输出是一个概率分布，从而要求输入的标记也以概率分布的形式出现，进而可以计算交叉熵。 

# 构建回归模型  
我们需要输入原始真实值（group truth），计算采用 softmax 函数拟合后的预测值，并且定义损失函数和优化器：  
#定义回归模型   
x = tf.placeholder(tf.float32, [None, 784])   
W = tf.Variable(tf.zeros([784, 10]))   
b = tf.Variable(tf.zeros([10]))   
y = tf.matmul(x, W) + b # 预测值  
在这里，我们要求 TensorFlow 用梯度下降算法以 0.5 的学习率最小化交叉熵。在这里也可以采用其他优化器，只需要调整tf.train.GradientDescentOptimizer 即可。  
#定义损失函数和优化器 
y_ = tf.placeholder(tf.float32, [None, 10]) # 输入的真实值的占位符  
#我们用tf.nn.softmax_cross_entropy_with_logits 来计算预测值y与真实值y_的差值，并取均值  
cross_entropy = tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits(y, y_))  
#采用 SGD 作为优化器  
train_step = tf.train.GradientDescentOptimizer(0.5).minimize(cross_entropy)  