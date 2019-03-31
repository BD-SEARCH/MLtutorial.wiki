
기존의 인공신경망은 순차적인 정보가 담긴 데이터를 처리하는 것에 어려움이 있다.

# RNN(Recurrent Neural Network)
- 순차적인 정보가 담긴 데이터(Sequence data)를 처리하는 데 용이
- 이전 상태의 hidden layers의 결과가 다음 순서의 hidden layers의 입력으로 들어가도록 설계
- 이전 상태를 보존하면서 새로운 상태를 받아들이기 때문에 **입력값의 시간 순서를 기억**
  - 순차적인 데이터 입력에 따라 문맥 정보 파악이 가능
  - 이론적으론 긴 Sequence Data를 처리할 수 있지만, 실제로는 비교적 짧은 Sequence Data만 효과적으로 처리한다 : 장기 의존성 문제
- RNN은 입력 값 크기의 제한이 존재하지 않는다. 그래서 길이의 제한이 없는 텍스트나 음성 분석에 많이 사용된다.

<img width="400" alt="2018-10-19 9 39 08" src="https://user-images.githubusercontent.com/13168096/47191508-e2dacf00-d382-11e8-8f44-eab997a5983a.png">

Unfold 형태로 바라본 RNN

## Backpropagation Through Time (BPTT)
- RNN은 Backprpagation과는 조금 다르게 학습시켜야 한다.
- RNN에선 현재 step과 이전 step이 연결되어 있기 때문에 시간을 거슬러 올라가며 backpropagation 진행
- 사용되는 함수
  - Softmax
    - 값의 분포에 따른 출현 **확률**
  - Cross-Entropy
    - 두 개의 확률 분포의 비슷한 정도를 나타내는 지표
    - 0에 가까울 수록 확률 분포가 비슷하다
    - softmax를 통해 나오는 예측값이 확률 분포이므로, 오차함수는 Cross-Entropy를 사용한다
- [수학적 관점으로 보는 BPTT](http://solarisailab.com/archives/1451)

### Vanishing gradient
- backpropagation through time에서, step의 길이가 길어질수록 편도함수 값이 0에 수렴하는 문제이다.
- Truncated BPTT (단기 BPTT)
  - 모든 시간에 대한 은닉층의 값을 저장하는 것 : 현실적으로 불가능
  - 기준 길이보다 오래된 값은 반영하지 않도록 한다
- 해결 방법
  - LSTM, GRU : RNN의 구조를 변형하여 문제 해결 ([link](http://solarisailab.com/archives/1667))
  - Bidirectional Recurrent Neural Networks (BRNNs): 데이터를 RNN 모델에 넣을 때 정방향/역방향의 두 방향으로 넣는다.
    - [Bidirectional Recurrent Neural Networks (BRNNs) 소개 – 양방향 Recurrent Neural Networks(RNNs)](http://solarisailab.com/archives/1515)

## RNN을 이용한 다양한 입출력

<img width="437" alt="2018-10-19 9 48 45" src="https://user-images.githubusercontent.com/13168096/47191773-31d53400-d384-11e8-8d0d-2f1c00015bff.png">

- one to one
  - perceptron. 신경망의 기본적인 구조
- one to many
  - image captioning : 이미지를 가지고 Sequence of words 생산
  - 이미지 -> 들판 위에 구름이 낀 하늘이 있다.
- many to one
  - Sentiment analysis
  - sequence of words -> sentiment
  - 주어진 문장의 감정 상태를 분석한다 (afinn, vader)
- many to many
  - Machine Translation
  - sequence of words -> sequence of words
  - 번역기
- many to many
  - Search term autocomplete
  - sequence of words -> sequence o words
  - 자동 완성 검색어
  
RNN은 입력된지 시간이 오래 지난 데이터는 잘 보존하지 못하는 문제가 있다. 이 문제를 해결하기 위해 LSTM이 개발되었다.

* [RNN과 LSTM을 이해해보자!](https://ratsgo.github.io/natural%20language%20processing/2017/03/09/rnnlstm/)
* [BRNN](http://solarisailab.com/archives/1515) : 이후의 정보도 기억하는 BRNN
