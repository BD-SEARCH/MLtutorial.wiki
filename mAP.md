## IoU (Intersection over Union)
- Ground Truth 영역과 Prediction 영역이 있을 때, 아래와 같이 정의한다.
	- `(두 영역의 교집합) / (두 영역의 합집합)`

![image](https://user-images.githubusercontent.com/22881216/73604276-40734900-45d1-11ea-990e-5539efb2dd3b.png)


## precision-recall 그래프
 - threshold 조절에 따른 precision과 recall 값의 변화를 표현한 그래프.

![image](https://user-images.githubusercontent.com/22881216/73604344-9e546080-45d2-11ea-9dd5-6597ae8e6dbb.png)


## AP (Average Precision)
- 여러 알고리즘의 성능을 정량적으로 비교하기 위해 사용하는 값.
- precision-recall 그래프의 아래 부분의 면적을 구하는 식으로 구할 수 있음
- 컴퓨터 비전의 물체인식 알고리즘의 성능 평가할 때 사용

![image](https://user-images.githubusercontent.com/22881216/73604348-aca27c80-45d2-11ea-999b-4aaf6bbd4994.png)


## mAP (mean Average Precision)

- AP를 물체 class별로 구해서 평균낸 값.

## reference

- https://medium.com/@jonathan_hui/map-mean-average-precision-for-object-detection-45c121a31173
- https://darkpgmr.tistory.com/162
- https://bskyvision.com/465
