# Dropout

Paper: Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). [Dropout: A Simple Way to Prevent Neural Networks from Overfitting](http://jmlr.org/papers/volume15/srivastava14a.old/srivastava14a.pdf). The journal of machine learning research, 15(1), 1929-1958.


![image](https://user-images.githubusercontent.com/22881216/65816695-1207ea80-e23a-11e9-923b-80f6dd564986.png)


- 학습 시 뉴런을 임의로 삭제하여 학습하는 방법. 
- 오버피팅을 억제하는 방법 중 하나이다.
- 훈련 시에는 임의의 비율(dropout ratio)만큼 뉴런을 삭제한다. 삭제된 뉴런의 값은 순전파/역전파하지 않는다.
- 시험 시에는 모든 뉴런의 값을 흘린다. 삭제된 뉴런의 값을 곱해서 값을 흘려야 하나 많은 딥러닝 프레임워크에선 비율을 곱하지 않는다.

(참고) 앙상블 학습
- 같은 모델을 여러 개 학습시킨 뒤, 각 모델의 출력값을 평균내어 결과로 사용하는 머신러닝의 방법
- 인공신경망에서도 정확도가 몇% 개선되는 효과를 보인다
- Dropout 또한 앙상블 학습과 비슷한 효과를 줄 수 있다.


## Reference

- paper
- https://luvimperfection.tistory.com/105