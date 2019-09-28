# Batch Normalization

## 01. Batch Normalization?

* 배치 정규화. 
* 미니배치 단위로 데이터 분포를 정규화하여 각 층의 활성화를 적당히 퍼트리도록 강제한다.
* Covariate Shift를 막기 위한 방법

### Covariate Shift

<img width="661" alt="스크린샷 2019-09-28 오후 10 13 57" src="https://user-images.githubusercontent.com/13168096/65817009-48933480-e23d-11e9-96d0-0b8e89d02c55.png">

* 학습하는 도중에 이전 layer의 파라미터 변화로 인해 현재 layer의 입력 분포가 바뀌는 현상.
* 이를 줄이기 위해서는
  * 각 layer로 들어가는 input을 whitening(input을 평균0, 분산1로 하는 것)해준다.
    * backpropagation과 무관하게 진행되기 때문에 특정 파라미터가 계속 커질 수 있다. 
  * Batch Normalization을 사용
    * 별도의 process가 아니라 training 시에 평균, 분산 조정 과정이 같이 조절되므로 whitening과 다르다.

## 02. 배치 정규화의 장점

* 학습 속도 개선
* 초깃값에 의존하지 않음: 초깃값을 잘 설정하지 않아도 각 층의 활성화값 분포가 고르게 된다
* 오버피팅 억제: 드롭아웃 등의 필요성 감소

## 03. 배치 정규화 방법

1. 미니배치의 데이터 분포가 평균이 0, 분산이 1이 되도록 정규화를 수행한다.
2. 아래 식에 따라 데이터의 확대 및 이동을 수행한다.

![image](https://user-images.githubusercontent.com/22881216/65816530-d1a76d00-e237-11e9-89f8-710e7924fca9.png)

* γ는 데이터의 확대를, β는 데이터의 이동을 담당한다.
* 초기값: γ는 1, β은 0으로 지정한다. (학습하면서 적당한 값으로 조정해 나간다)

## 04. Reference

* 밑바닥부터 시작하는 딥러닝 - 6장