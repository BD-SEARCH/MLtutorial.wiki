# Dropout

[[Overfitting]]의 해결책 중 하나. Dropout은 탈락, 낙오라는 뜻을 가지고 있다.

Dropout은 2012년 발표된 일종의 regularization 방법이다. 2015년 발표된 Batch normalization의 부수적인 효과 중 하나가 regularization이기 때문에 Dropout을 쓰지 않기도 한다.


## 01. Dropout이란?

![image](https://user-images.githubusercontent.com/22881216/65816695-1207ea80-e23a-11e9-923b-80f6dd564986.png)

- 전체 weight를 계산에 참여시키는 것이 아니라 layer에 포함된 weight 중에서 일부만 참여시킨다. 
- 즉, 학습 시 뉴런을 임의로 삭제하여 학습하는 방법
- 훈련 시에는 **임의의 비율(dropout ratio)** 만큼 뉴런을 삭제한다. 삭제된 뉴런의 값은 순전파/역전파하지 않는다.
- 시험 시에는 모든 뉴런의 값을 흘린다. 삭제된 뉴런의 값을 곱해서 값을 흘려야 하나 많은 딥러닝 프레임워크에선 비율을 곱하지 않는다.

## 02. Dropout 사용하기

## 03. Ensemble

![image](https://user-images.githubusercontent.com/13168096/66041495-f0b63f80-e554-11e9-9b96-622198c29a87.png)

- 앙상블 학습
- 데이터를 여러 개의 training set으로 나누어서 동시에 학습을 진행해서 모든 training set에 대한 학습이 끝나면 결과를 통합하는 방법
  - 통합? : 같은 모델을 여러 개 학습시킨 뒤, 각 모델의 출력값을 평균내어 결과로 사용한다.
- 인공신경망에서도 정확도가 최소 2~4% 개선되는 효과를 보인다
- Dropout 또한 앙상블 학습과 비슷한 효과를 줄 수 있다.

## Reference

- paper: [Dropout: A Simple Way to Prevent Neural Networks from Overfitting](http://jmlr.org/papers/volume15/srivastava14a.old/srivastava14a.pdf), Srivastava, _JMLR_, 2014
- https://luvimperfection.tistory.com/105