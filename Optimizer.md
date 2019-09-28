최적화: loss function의 값을 최대한 낮추는 매개변수, 즉 매개변수의 최적값을 찾는 과정

## 01. Optimizer의 종류

### 1-1. Gradient Descent

![image](https://user-images.githubusercontent.com/13168096/65816585-788c0900-e238-11e9-8e01-34ef33f71cb7.png)

Neural net의 weight를 조정할 때 사용하는 방법. 네트워크의 output과 실제 결과값 사이의 차이 loss를 최소화하기 위해 기울기를 이용하는 방법. Gradient descent에서는 네트워크의 파라미터에 대해 gradient의 반대 방향으로 일정 크기만큼 이동하는 것을 반복하여 loss를 최소화하는 파라미터 값을 찾는다.

단점: 최적값을 찾아 한 칸 전진할 때마다 모든 data를 넣어줘야 한다. 학습이 굉장히 오래 걸린다.


### 1-2. 확률적 경사 하강법 (Stochastic Gradient Descent. SGD)

![image](https://user-images.githubusercontent.com/13168096/65816480-049d3100-e237-11e9-8f28-6b5cd44a6322.png)

[역전파하강법(Backpropagation)](https://github.com/BD-SEARCH/MLtutorial/wiki/Backpropagation)을 이용해 매개변수를 최적화하는 방법. Gradient Decent에 비해 mini batch를 이용해 조금씩 훑어보고 나아간다.

![image](https://user-images.githubusercontent.com/22881216/65815810-1549a900-e22f-11e9-8e8c-12858a1da515.png)

단점: 최적화를 할 때 learning rate가 낮으면 loss function의 최소값으로 곧장 최적화하지 못하고, 지그재그로 이동하면서 최적화한다. 반면 learning rate가 높으면 최적화를 하지 못한다.

![image](https://user-images.githubusercontent.com/13168096/65816541-eedc3b80-e237-11e9-8442-6a4aa920b2f0.png)


> Gradient Descent와 Stochastic Gradient Descent는 방향성과 step size에서 문제가 생겼다.
>
> 이를 해결하기 위한 여러 Optimizer가 등장했다.
>
> 방향성 해결: Momentum, NAG
>
> Step size 해결: Adagrad, RMSProp, AdaDelta
>
> 방향성+Step size 해결: Adam, Nadam


### 1-3. 모멘텀 (Momentum)

SGD가 지그재그로 움직이며 최적화되는 문제를 해결한 방법. 갱신 경로가 공이 그릇 바닥을 구르듯 움직인다.

![image](https://user-images.githubusercontent.com/22881216/65815928-73c35700-e230-11e9-80a1-9260440ec6c9.png)


### 1-4. AdaGrad

SGD, 모멘텀은 학습률(η) 값이 학습에 큰 영향을 준다는 문제가 있다. 너무 작으면 학습 시간이 너무 오래 걸리고, 너무 크면 학습이 제대로 이뤄지지 않는다. 학습을 하면서 학습률을 점차 줄여가는 학습률 감소(learning rate decay) 기법을 이용해 해결할 수 있다.

AdaGrad는 학습률 감소 기법을 각각의 매개변수에 맞춤형으로 적용한 방법이다. 매개변수 갱신이 크게 될수록 다음 번의 학습률을 낮춘다.


![image](https://user-images.githubusercontent.com/22881216/65816037-e84ac580-e231-11e9-94b2-b3fd55eb3fc6.png)


### 1-5. Adam

최적화에 의한 갱신 경로를 바꾸는 모멘텀, 학습률을 바꾸는 AdaGrad를 조합해서 만든 최적화 기법이다.


## 02. Optimizer 간의 비교

**최적화 기법에 따른 갱신 경로**
![image](https://user-images.githubusercontent.com/22881216/65816095-9ce4e700-e232-11e9-8449-8842d3b564c3.png)


**MNIST 데이터셋으로 본 loss 값 변화**
![image](https://user-images.githubusercontent.com/22881216/65816110-b4bc6b00-e232-11e9-9520-e3abe7064db1.png)




## 03. Reference

* 밑바닥부터 시작하는 딥러닝 - 6장 학습 관련 기술들