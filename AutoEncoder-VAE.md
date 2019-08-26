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

