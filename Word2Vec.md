# Word2Vec

## 1. Word2vec의 필요성

NLP (Natural Language Processing, 자연어처리) : 컴퓨터가 인간이 사용하는 언어를 이해하고 분석할 수 있게 ㅎ는 분야

ex) 'Naive Bayes'를 사용한 스팸 메일 분류기

- 성능 자체는 좋지만, **단어가 다른 단어와 어떤 차이점을 가지는지는 이해할 수 없다** -> 벡터화 고안

## 2. Word2Vec의 등장

NNLM -> RNNLM -> CBOW, Skip-gram (2013) -> word2vec

### 1) NNLM(Feed-Forward Neural Net Language Model)

![image](https://user-images.githubusercontent.com/13168096/55790534-849fd500-5af7-11e9-9e1c-bc1d3857fd82.png)

#### a. 구성

Input layer, projection layer, hidden layer, output layer

1. 문장에서 현재 보고 있는 단어 **이전의 단어 N개**를 one-hot encoding으로 vector화 한다
2. vocab size를 V라 하고, projection layer의 size를 P라 했을 때, 1.의 vector들은 VxP 크기의 projection matrix에 의해 다음 레이어로 들어간다
3. 2.의 값을 input이라 생각하고, 크기 H의 hidden layer를 거쳐 output layer에서 각 단어들이 나올 확률을 계산한다
4. 이를 back-propagation해서 네트워크의 weight를 최적화한다

1-4에서 사용하게 될 단어의 vector들은 projection layer의 값으로서, 각 단어들은 크기 P의 vector가 된다

- 현재의 neural network 기반 단어 학습 모델은 거의 이 모델에서부터 발전

#### b. NNLM의 단점

- 몇개의 단어를 볼 건지에 대한 파라미터 N이 고정되어야 하고, 따로 정해줘야 한다
- **이전의 단어들**에 대해서만 신경쓰고 뒤의 단어는 고려하지 못한다
- 느리다 (치명적)

#### c. 계산 시간

- 단어들을 projection 시키는 것 (2) : NxP
- projection layer에서 hidden layer로 넘어가는 것 (3) : NxPxH
- hidden layer에서 output layer로 넘어가려면 모든 단어에 대한 확률 계산 (3) : HxV

- = NxP + NxPxH + HxV

보통 vocab size V는 1,000만 개 정도.  N=10, P=500, H=500.

O(HxV) = O(50억)

#### d. 개선

HxV -> Hxln(V) : O(NxPxH) = O(250만)

### 2) RNNLM(Recurrent Neural Network)

![image](https://user-images.githubusercontent.com/13168096/55791239-07755f80-5af9-11e9-9b19-df732db6e77c.png)

- NNLM을 RNN형태로 변형 (projection layer가 없다)

#### a. 구성

Input, hidden, output layer

- hidden layer에 recurrent한 연결이 있어 이전 시간의 hidden layer의 입력이 다시 입력되는 형식

U : word embedding으로 사용

H : hidden layer의 크기

각 단어는 길이 H의 vector로 표현된다.

#### b. RNNLM의 특징

- NNLM과 다르게 몇 개의 단어인지에 대해 정해줄 필요가 없다.
- 학습시켜줄 글의 단어를 순차적으로 입력하는 방식으로 학습 진행
  - recurrent한 부분이 short-term memory 역할을 하면서 이전 단어를 보는 효과

#### c. RNNLM의 연산량

- input layer에서 hidden layer로 넘어가는 것 : H
- hidden(t-1)에서 hidden(t)로 넘어가는 vector 계산 : HxH
- hidden layer에서 output결과를 내기 위해 모든 단어에 대해 확률계산 : HxV

복잡도 : O(HxH + HxV)

#### d. 개선

 V -> ln(V).

복잡도 : O(HxH)

H = 500 -> O(24만)

- NNLM이 O(250만)이었던 것을 생각하면 1/N배 줄어든 것

----

NNLM, RNNLM 은 단어를 벡터화하는 데 좋은 방법이지만, 학습이 너무 느리다.

이걸 해결하기 위해 word2vec이 등장하였다.