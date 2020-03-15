본문을 읽기 전에 [[regularization]]을 읽고 오시면 좋습니다.

------

# 1. L1, L2 norm

## 1-1. Norm?

norm? 벡터의 크기(길이)를 측정하는 방법. 두 벡터 사이의 거리를 측정하는 방법

![image](https://user-images.githubusercontent.com/13168096/76693531-1326ba00-66aa-11ea-92da-78700b3f3bb1.png)

* p : Norm 의 차수
  * p = 1 : L1 Norm
  * P = 2 : L2 Norm
* n은 해당 벡터의 원소 수

### (1) L1 norm

<img width="796" alt="스크린샷 2020-03-15 오전 10 47 31" src="https://user-images.githubusercontent.com/13168096/76693546-63058100-66aa-11ea-81ba-de74015b61b0.png">

- 벡터 p, q 의 각 원소들의 차이의 절대값의 합

>vector p = (3,1,-3), q = (5,0,7)
>
>p,q의 L1 norm : |3-5| + |1-0| + |-3 -7| = 2 + 1 + 10 = 13

### (2) L2 norm

![image](https://user-images.githubusercontent.com/13168096/76693556-892b2100-66aa-11ea-8dbd-cdb026f7913d.png)

- 벡터 p, q 의 유클리디안 거리(직선 거리)

- q 가 원점일 경우 벡터 p, q의 L2 Norm : 벡터 p 의 원점으로부터의 직선거리를 의미
  - p = (x_1, x_2, ... , x_n), q = (0, 0, ... , 0)

### (3) Difference btw L1, L2 norm

![image](https://user-images.githubusercontent.com/13168096/76693567-af50c100-66aa-11ea-9a91-316e28a3c21f.png)

- L1 Norm : 빨간색, 파란색, 노란색 선으로 표현 가능

- L2 Norm : 초록색 선으로만 표현 가능

- L1 Norm 은 여러가지 path 를 가지지만 L2 Norm 은 Unique shortest path 를 가진다
  - Ex.
    - p = (1, 0), q = (0, 0) 일 때 L1 Norm = 1, L2 Norm = 1 로 값은 같지만 여전히 Unique shortest path.

## 1-2. L1, L2 Loss

### (1) L1 Loss

![image](https://user-images.githubusercontent.com/13168096/76693588-06ef2c80-66ab-11ea-9769-b37a6beba626.png)

> y_i : label
>
> f(x_i) : output

**L1 Loss** : label과 output 사이의 오차 값의 절대값을 구한 후 그 오차들의 합

 - 동의어
      - Least absolute deviations(LAD)
      - Least absolute Errors(LAE)
      - Least absolute value(LAV)
      - Least absolute residual(LAR)
      - Sum of absolute deviations

### (2) L2 Loss

![image](https://user-images.githubusercontent.com/13168096/76693694-f5a71f80-66ac-11ea-8dc7-10f529c6f993.png)



**L2 Loss** : 오차의 제곱의 합

- 동의어 : Least squares error(LSE)

### (3) Difference btw L1 Loss, L2 Loss

- L1 Loss의 단점 : 0인 지점에서 미분이 불가능하다
- L2 Loss 는 직관적으로 오차의 제곱을 더하기 때문에 Outlier 에 더 큰 영향을 받는다.
  - L1 Loss 가 L2 Loss 에 비해 Outlier 에 대하여 더 Robust하다.
  - L1 Loss : Outlier 가 적당히 무시되길 원할 때 사용
  - L2 Loss : Outlier 의 등장에 신경써야 하는 경우

# 2. L1, L2 regularization

## 2-1. L1 regularization (Lasso)

### (1) 수식

![image](https://user-images.githubusercontent.com/13168096/76693971-2177d480-66b0-11ea-8675-0785c9fb424f.png)

- 실험 case에 따라 앞의 1/n/ 1/2가 달라지는 경우가 있다.
- λ : 상수. 0에 가까울 수록 정규화의 효과는 없어진다

### 

<img width="274" alt="스크린샷 2020-03-15 오후 12 09 15" src="https://user-images.githubusercontent.com/13168096/76694423-d1037580-66b5-11ea-8643-244673030640.png">

- C_0 : 원래의 cost function

### (2) 특징

- cost function에 가중치의 절대값을 더해준다는 것이 중요
  - 가중치 w에 대해 편미분을 하면
  - <img width="496" alt="스크린샷 2020-03-15 오후 12 09 17" src="https://user-images.githubusercontent.com/13168096/76694422-cfd24880-66b5-11ea-9953-5a9bec6b8966.png">
  - w값 자체를 줄이는 것이 아닌 **w의 부호에 따라 상수값을 빼주는 방식**으로 regularization 수행

- 기존의 cost function 에 가중치의 크기가 포함되면서 **가중치가 너무 크지 않은 방향으로 학습**

- L1 Regularization 을 사용하는 Regression model

  : Least Absolute Shrinkage and Selection Operater(Lasso) Regression

## 2-2. L2 regularization (Lidge)

### (1) 수식



![image](https://user-images.githubusercontent.com/13168096/76694013-95b27800-66b0-11ea-89a1-198799e13c2e.png)

- 실험 case에 따라 앞의 1/n/ 1/2가 달라지는 경우가 있다.
- L : 기존의 cost function
- n : train data의 수
- λ : regularization 변수. 상수. 0에 가까울 수록 정규화의 효과는 없어진다
- w : 가중치

<img width="261" alt="스크린샷 2020-03-15 오후 12 08 25" src="https://user-images.githubusercontent.com/13168096/76694402-b16c4d00-66b5-11ea-9a8c-ba9a074ed8ed.png">

- C_0 : 원래의 cost function

### (2) 특징

- L(기존의 cost function)에 가중치를 포함하여 더함으로써
  - L이 작아지는 방향으로 학습
  - w이 작아지는 방향으로 학습
    - w에 대해 편미분하면 값이 작아지는 방향으로 진행하게 된다 : Weight decay
    - <img width="309" alt="스크린샷 2020-03-15 오후 12 07 45" src="https://user-images.githubusercontent.com/13168096/76694401-af09f300-66b5-11ea-84c8-cb8c3bedf71c.png">
    - weight decay에 의해 특정 가중치가 비이상적으로 커지고 학습에 큰 영향을 끼치는 것을 방지

- L2 Regularization 을 사용하는 Regression model 

  : Ridge Regression

## 2-3. Difference btw L1,L2 regularization

### (1) Regularization

- 가중치 w 가 작아지도록 학습한다는 것? Local noise 에 영향을 덜 받도록 하겠다는 것
- **Outlier 의 영향을 더 적게 받도록 하겠다는 것**

### (2) 예시

![image](https://user-images.githubusercontent.com/13168096/76694039-09ed1b80-66b1-11ea-95db-11d119195a17.png)

- a,b에 대하여 L1 norm 계산시

![image](https://user-images.githubusercontent.com/13168096/76694047-12dded00-66b1-11ea-9a5e-0efcf387174f.png)

- a,b에 대하여 L2 norm 계산시

![image](https://user-images.githubusercontent.com/13168096/76694049-183b3780-66b1-11ea-8afa-aa1f403adeea.png)

- L1 Norm:  경우에 따라 특정 Feature(벡터의 요소) 없이도 같은 값을 낼 수 있다
- L2 Norm : 각각의 벡터에 대해 항상 Unique 한 값을 낸다.

![image](https://user-images.githubusercontent.com/13168096/76694050-24bf9000-66b1-11ea-8dc2-65ba3d94c86b.png)

### (3) 결론

- L1 Norm 은 파란색 선 대신 빨간색 선을 사용하여 특정 Feature 를 0으로 처리하는 것이 가능하다. 
- **L1 Norm 은 Feature selection 이 가능**
  - 이 특징은 L1 Regularization 에 동일하게 적용 될 수 있다. 
  - L1 은 Sparse model(coding) 에 적합
  - convex optimization 에 유용하게 쓰인다.



![image](https://user-images.githubusercontent.com/13168096/76694052-32751580-66b1-11ea-93a3-797d435b2c0b.png)

단, L1 Regularization 의 경우 위 그림처럼 미분 불가능한 점이 있기 때문에 Gradient-base learning 에는 주의가 필요하다.



# reference

- https://m.blog.naver.com/laonple/220527647084
- https://light-tree.tistory.com/125
- https://en.wikipedia.org/wiki/Taxicab_geometry
- https://towardsdatascience.com/regularization-the-path-to-bias-variance-trade-off-b7a7088b4577
- https://www.quora.com/When-would-you-chose-L1-norm-over-L2-norm
- https://www.stand-firm-peter.me/2018/09/24/l1l2/
- https://m.blog.naver.com/laonple/220527647084
- https://ratsgo.github.io/machine%20learning/2017/10/12/terms/