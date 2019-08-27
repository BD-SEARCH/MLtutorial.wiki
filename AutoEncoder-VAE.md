# AutoEncoder

## AutoEncoder란?

![image](https://user-images.githubusercontent.com/13168096/63668576-72a6a080-c812-11e9-800f-50f26648dd74.png)

입력을 출력으로 복사하는 신경망

* 위 그림처럼 hidden layer의 뉴런 수를 input layer보다 작게 해서 data를 압축(=차원을 축소)하거나 input data에 noise를 추가한 후 원본을 복원할 수 있도록 network를 학습시키기도 한다.

## AutoEncoder의 구성

* Encoder : recognition network. input을 내부 표현으로 변환
* Decoder : generative network. 내부 표현을 output으로 변환

AutoEncoder는 input, output의 뉴런 수가 같다는 것만 제외하면 일반적인 MLP와 동일한 구조. AutoEncoder는 입력을 재구성하기 때문에 output을 reconstruction이라고도 한다. 손실함수는 input과 reconstruction(output)의 차를 가지고 계산한다.

## AutoEncoder의 종류

### 01. Undercomplete AutoEncoder

hidden layer의 뉴런이 input보다 작으면 input이 저차원으로 표현되는데 이를 Undercomplete AutoEncoder라고 한다. Undercomplete AutoEncoder는 output이 input과 같은 것을 출력하게 하기 위해 학습해야 한다. 이러한 학습을 통해 undercomplete AutoEncoder는 input에서 가장 중요한 feature를 학습하도록 만든다.

### 02. Stacked AutoEncoder

![image](https://user-images.githubusercontent.com/13168096/63750655-d6030200-c8e8-11e9-9b6b-a1719eba3b0f.png)

deep AutoEncoder라고도 한다. 여러 개의 hidden layer를 가지는 AutoEncoder. 레이어를 추가 할수록 AutoEncoder가 더 복잡한 부호화를 학습할 수 있다. hidden layer를 기준으로 대칭적인 구조를 가진다.

#### 학습 기법 a. weight 묶기

AutoEncoder가 hidden layer를 기준으로 완벽하게 대칭일 경우에는 일반적으로 encoder의 weight와 decoder의 weight를 묶어준다. 그렇게 하면 네트워크의 weight 수가 절반으로 줄어듦으로 학습 속도를 높일 수 있고 overfitting을 줄일 수 있다.

![image](https://user-images.githubusercontent.com/13168096/63750985-8113bb80-c8e9-11e9-9057-1269ec55a273.png)

AutoEncoder가 N개의 층을 가지고 있고 ![image](https://user-images.githubusercontent.com/13168096/63751202-d4860980-c8e9-11e9-8db2-7ce6e36448cd.png)이 L번째 층의 weight를 나타낸다고 할 때 decoder의 weight는 ![image](https://user-images.githubusercontent.com/13168096/63751145-b8826800-c8e9-11e9-83f1-b9224c2580b2.png)로 정의할 수 있다.

#### 학습 기법 b. 한 번에 한 층씩 학습하기

![image](https://user-images.githubusercontent.com/13168096/63751402-3e061800-c8ea-11e9-9530-f64d81e089fc.png)

한 번에 AutoEncoder 하나를 학습하고 이를 쌓아올려서 한 개의 Stacked AUtoEncoder를 만드는 것이 훨씬 빠르다. deep한 AutoEncoder일 경우에 유용하다

> 단계1. 첫 번째 AutoEncoder는 input을 재구성하도록 학습
> 단계2. 두 번째 AutoEncoder가 첫 번째 hidden layer(Hidden1)의 출력을 재구성하도록 학습
> 단계3. 단계 1-2의 AutoEncoder를 합쳐 최종적으로 하나의 Stacked-AutoEncoder를 구현

### Stacked AutoEncoder를 이용한 비지도 사전 학습

![image](https://user-images.githubusercontent.com/13168096/63751804-051a7300-c8eb-11e9-9a7d-5f4c6ac54397.png)

대부분이 label되지 않은 dataset이 있을 때, 전체 데이터를 사용해 Stacked-AutoEncoder를 학습시킨다. 그 후 AutoEncoder의 하위 layer를 재사용해 classification과 같은 문제를 해결하기 위한 신경망을 만들고 label된 데이터를 사용해 학습시킬 수 있다.


### Denosing AutoEncoder

![image](https://user-images.githubusercontent.com/13168096/63751840-182d4300-c8eb-11e9-9209-700dfa9fe1d8.png)

AutoEncoder가 의미있는 feature를 학습하도록 제약을 주는 다른 방법은 input에 noise를 추가하고 noise가 없는 원본 input을 재구성하도록 학습시키는 것. noise는 input에 Gaussian noise를 추가하거나 dropout처럼 랜덤하게 input node를 꺼서 발생시킨다.


### Sparse AutoEncoder





# Reference

EXCELSIOR-JH의 블로그 : [link](https://excelsior-cjh.tistory.com/187)