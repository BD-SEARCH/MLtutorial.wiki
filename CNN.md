# CNN

CNN(Convolution Neural Network)는 **주변의 데이터를 함께 보아 데이터의 특징을 뽑아 내는** Layer이다. CNN은 위치에 의미가 있는 데이터에 많이 사용한다. 이미지 분석에 사용하는 VGG나 텍스트 분석에 많이 사용하는 TextCNN 등에 많이 사용된다.

## (1) Zero Padding
- 사이즈 유지를 위해 모퉁이에 0을 추가한다

## (2) Convolution(합성곱)
- 특정 패턴이 있는지 박스로 훑으며 마킹한다.
  - 여러가지 조각 필터로 해당 패턴이 이미지 위에 있는지 확인.
- Convolution 박스로 밀고 나면, 숫자가 나온다. 이를 Activation(ReLu)에 넣어 나온 값으로 이미지 지도를 새로 그린다.

- 입력 함수의 값이 **특징 함수의 값과 얼마나 일치하는지** 알아내는 함수이다.
- 이미지/음성에서 특정 패턴을 추출할 때 많이 사용한다.
- Convolution을 통해 특징을 뽑아 내는데 filter 개수와 크기만 정해 주면, filter를 자동으로 생성한다.
- 이미지로 예를 들면 이미지에 있는 특징(뾰족함, 부드러움 등)을 자동으로 추출해 낸다고 볼 수 있다.
- Deconvolution(역합성곱)
  * convolution을 역으로 수행하는 과정으로 feature map의 크기를 늘리는 과정이다.
  * CNN의 결과를 가지고 원래 이미지를 다시 만들고 싶을 때 사용할 수 있다.

참고 자료
* [컨볼루셔널 네트워크를 이용한 이미지 인식의 개념](http://bcho.tistory.com/1149)
* [컨볼루션(Convolution) 이해하기](https://brunch.co.kr/@chris-song/24)
* [Deconvolution 개념](http://3months.tistory.com/209)
* 딥러닝 (CNN) 직관적 이해 - [\(1\)](http://hamait.tistory.com/535), [\(2\)](http://hamait.tistory.com/536)
* [딥러닝에서 사용되는 여러 유형의 Convolution 소개](https://zzsza.github.io/data/2018/02/23/introduction-convolution/)
* [눈으로 보는 CNN](http://cs231n.github.io/convolutional-networks/)

## (3) MaxPooling
- 사이즈를 점진적으로 줄이는 MaxPooling
- n*n(pool)을 최댓값 한 개(max)로 줄인다.
- 선명한 정보만 남겨서 판단과 학습이 쉬워진다. 노이즈가 줄어들어서 노이즈로 인한 잘못된 판단을 줄인다. 덤으로 융퉁성도 확보한다.

Convolution (패턴을 쌓아가며 점차 복잡한 패턴을 인식) + MaxPooling (사이즈를 줄여가며 더욱 추상화한다)

## (4) FC : Fully Connected
- Convolution과 MaxPooling(생략 가능)을 반복하면 반복할수록 추상적인 특징이 남는다. 
- 제일 마지막에 추상화가 끝난 데이터를 Fully Connected Layer에 넣어 판단하는 경우가 많다.


## (5) One-by-One(1X1) Convolution

- Channel 수를 조절하기 위한 Convolution
- 높은 차원을 낮은 차원으로 축소하는 Dimension Reduction에 사용 가능
  - 차원 수가 줄어들면 불필요한 feature가 사라자는 효과를 가진다.
  - 파라미터 수를 줄여 연상량을 감소시킬 수 있다.
  - 비선형성을 증가시킬 수 있다.
- 많은 featute 중에서 꼭 필요한 feature를 남기기 위해 사용한다고 볼 수 있음
- 근처의 데이터는 보지 않고 자기 자신의 데이터만 보기 때문에 패턴 인식에 사용하지는 않음
 


# Example

* [CNN 만들기](https://github.com/BD-SEARCH/MLtutorial/wiki/CNN-%EB%A7%8C%EB%93%A4%EA%B8%B0)
