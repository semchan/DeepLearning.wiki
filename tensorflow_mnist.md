http://www.cnblogs.com/rgvb178/p/6052541.html  
network implementation:  
http://blog.csdn.net/oliverkingli/article/details/73849228  
https://github.com/gskielian/JPG-PNG-to-MNIST-NN-Format  
how to install matplotlib?  apt-get install python-matplotlib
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

# 训练模型
已经设置好了模型，在训练之前，需要先初始化我们创建的变量，以及在会话中启动模型。  
#这里使用 InteractiveSession()来创建交互式上下文的 TensorFlow 会话  
#与常规会话不同的是，交互式会话会成为默认会话  
#格法（如 tf.Tensor.eval 和 tf.Operation.run）都可以使用该会话来运行操作（OP）  
sess = tf.InteractiveSession()  
tf.global_variables_initializer().run()  
我们让模型循环训练 1000 次，在每次循环中我们都随机抓取训练数据中 100 个数据点，来替换之前的占位符。  
#Train  
for _ in range(1000):  
batch_xs, batch_ys = mnist.train.next_batch(100)  
sess.run(train_step, feed_dict={x: batch_xs, y_: batch_ys}   
这种训练格式称为随机训练（stochastic training），使用 SGD 格法进行梯度下降，也就是每次从训练数据集中随机抓取一小部分数据进行梯度下降训练。正如我们在 4.7.5 节中讲到的，与每次对所有训练数据进行计算的 BGD 相比，SGD 既能够学习到数据集的总体特征，又能够加速训练过程。模型训练好了之后，如何来评估模型的性能呢？  

# 评估模型
tf.argmax(y,1)返回的是模型对任一输入 x 预测到的标记值，tf.argmax(y_,1)代表正确的标记值。我们用 tf.equal 来检测预测值和真实值是否匹配，并且将预测后得到的布尔值转化成浮点数，并取平均值。代码如下：  
#评估训练好的模型  
correct_prediction = tf.equal(tf.argmax(y, 1), tf.argmax(y_, 1)) # 计算预测值和真实值  
accuracy = tf.reduce_mean(tf.cast(correct_prediction, tf.float32)) # 布尔型转化为浮点数，并取平均值，得到准确率  
#计算模型在测试集上的准确率  
print(sess.run(accuracy, feed_dict={x: mnist.test.images,  
y_: mnist.test.labels}))  
评估模型输出的结果为：  
0.9179   
也就是说，最终的准确率是 91.7%。接下来我们用卷积神经格络（CNN）模型，配合TensorBoard可视化工具，直观地看看在训练过程中都发生了什么，以及能不能得到更高的准确率  