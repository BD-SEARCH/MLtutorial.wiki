
# 기초 개념

## Language Model

Language Model은 k개의 단어 배열이 나왔을 때 실제로 그런 배열이 나올 확률을 의미한다. 즉, 단어 시퀀스에 대한 확률 분포이다. 예를 들어, P(I am a boy) = 0.001, P(I a boy am) = 0.000000000001 과 같이 나타낼 수 있다. Language Model은 모델을 만들 때 사용한 문서들에 따라 크게 달라진다. IT 블로그의 글을 중심으로 학습을 했다면 IT 용어들이 많이 쓰인 시퀀스의 확률이 높게 나올 것이다.

Language Model에는 unigram model과 n-gram model이 있다. unigram model은 단어 시퀀스의 확률을 계산할 때 단순히 각각의 단어가 나올 확률을 곱해서 계산한다. n-gram model은 단어 시퀀스 확률을 계산할 때, 앞에 n-1개의 단어 시퀀스가 나올 때 그 다음에 나온 단어가 나올 확률의 곱으로 계산한다. 자세한 내용은 아래 블로그에 설명이 되어 있다.

* [확률론적 언어 모형](https://datascienceschool.net/view-notebook/a0c848e1e2d343d685e6077c35c4203b/)
* [언어 모델](https://ratsgo.github.io/from%20frequency%20to%20semantics/2017/09/16/LM/)

모델을 만들 때 사용한 문서에 따라 확률값이 크게 달라지는 점을 이용하여, 문서 분류에도 사용할 수 있다. IT 문서로 만든 language model, 연예 문서로 만든 language model 등 문서 주제별로 각각 language model을 만든다. 주제별 language model로 각각 단어 시퀀스가 나올 확률을 계산하면, 가장 큰 값을 반환한 language model의 주제가 글의 주제라고 볼 수 있을 것이다.

현실적으로 unigram model이나 2-gram model을 사용하는 것이 한계이다. 데이터의 크기가 지수적으로 증가하기 때문이다. 그래서 n 값이 너무 크면 모델을 저장하는 것도 문제이고, 경우의 수가 너무 많아서 model이 학습하지 못한 단어의 쌍도 많이 나오게 된다. 데이터의 양이 아주 많지 않다면 2-gram model도 잘 동작하지 않아서 unigram model을 사용해야 한다.

## TF-IDF

TF-IDF(Term Frequency-Inverse Document Frequency)는 문서 내에서 가장 **비중있게 다루는 단어**가 무엇인지 나타내는 지표이다. 특정 단어가 문서에서 나오는 빈도가 높으면서, 나오는 문서 수가 적을수록 값이 크다. 여러 문서에서 골고루 나오는 단어(있습니다, 입니다 등)는 별 의미가 없다고 간주하고, 한 문서에서만 자주 나오는 단어(키워드, 전문 용어, 고유 명사 등)는 많은 의미가 있다고 간주한다.

<img width="617" alt="2018-10-14 6 35 38" src="https://user-images.githubusercontent.com/13168096/46914961-0519c900-cfe0-11e8-97ce-66578f74547e.png">

TF-IDF는 TF(Term Frequency)와 IDF(Inverse Frequency)의 곱으로 나타낸다. TF는 단어가 많이 나올수록 값이 커지고 IDF는 단어가 나온 문서가 적을수록 값이 커진다. 두 문서 간의 유사도를 계산할 때 TF-IDF 값이 큰 단어를 중심으로 비교할 수도 있다. 자세한 내용은 아래 참고 링크에서 확인할 수 있다.

* [언론사가 알아야 할 알고리즘③ TF-IDF](https://www.bloter.net/archives/264262)
* [TFIDF – Term Frequency Inverse Document Frequency](http://euriion.com/?p=411929): tf-idf 개념을 설명하는 한글 문서.
* [TF-IDF에 대한 이해 - TFIDF 유사도 구하기](http://meoyameoya.tistory.com/4)


## Naive Bayes Classifier

Bayes Theorem은 아래와 같이 사전 확률과 사후 확률을 서로 바꿨을 때 확률을 계산하는 공식이다.

`P(A|B) = P(B|A)P(A)/P(B)`

이 공식은 스팸 필터를 만들 때 많이 사용된다. 우리가 관찰할 수 있는 값인 "스팸 문서에서 어느 단어가 나올 확률"을 통해 "어느 단어가 나왔을 때 스팸 문서일 확률"을 유도할 수 있기 때문이다.

* [나이브 베이즈 분류기 (ratsgo's blog)](https://ratsgo.github.io/machine%20learning/2017/05/18/naive/)
* [나이브 베이즈 분류기 (Bool)](http://untitledtblog.tistory.com/31)
* [베이지언 룰을 이용한 스팸 필터 구현](https://www.ibm.com/developerworks/community/blogs/9e635b49-09e9-4c23-8999-a4d461aeace2/entry/174), [스팸 필터 개선하기](https://www.ibm.com/developerworks/community/blogs/9e635b49-09e9-4c23-8999-a4d461aeace2/entry/175)

## Embedding

인공신경망 모델의 입력값은 숫자이다. 텍스트를 딥러닝에 이용하려면 숫자 형태로 되어 있는 Vector 형태로 바꿔주어야 한다. 이 것을 단어/문장/글을 임베딩(Embedding)한다고 부른다. 

### One-hot Encoding

가장 간단한 방법으로는 한 단어에 하나의 차원을 할당하는 one-hot encoding 이 있다. 이 방법은 **단어 간의 연관성을 전혀 고려하지 않는다**는 단점이 있다. 또한, 단어 하나당 차원 하나가 필요해서 단어가 많아지면 차원 수도 급격히 늘어난다.

예를 들어 단어가 '인공지능', '공부', '학습'만 존재한다고 가정하자. One-hot encoding을 이용하면 아래와 같이 vector로 나타낼 수 있다.

* 인공지능=[1, 0, 0]
* 공부=[0, 1, 0]
* 학습=[0, 0, 1]

단어가 3개 뿐인데도 차원이 3개가 있어야 vector로 나타낼 수 있다. 단어가 100만개라면 100만 차원이 필요할 것이다. 또한, 각각의 단어 vector가 모두 orthogonal(직교)하기 때문에 모든 단어의 코사인 유사도는 0이다. '공부'라는 단어와 '학습'이라는 단어는 비슷한 점이 있지만, 이와 같이 단어를 vector로 나타내면 코사인 유사도는 0이다.

### Word Embedding model

Word Embedding model은 제한된 차원으로 단어를 vector로 나타내는 방법이다. 유사한 단어라도 단어 vector의 코사인 유사도가 0이라는 one-hot encoding의 단점을 해결하였다. 대표적인 방법으로는 **Word2Vec**이 있다. 사용 가능한 라이브러리로는 단어를 벡터로 바꿔 주는 gensim이 있다.

이 모델로 학습한 단어 벡터는 다음과 같은 성질을 갖는다. 근처에 나온 단어일수록 서로 같이 나오는 빈도가 높다. 예를 들어 '아이폰 성능'이라는 문장이 나오는 빈도가 높다면 '아이폰' 벡터와 '성능' 벡터의 위치가 비슷한데, 이 것을 두 벡터 간의 유사도가 높다고 말한다. 단어 벡터를 더하고 빼도 그 관계가 유지된다. 예를 들어 의사-여자+남자와 같은 연산을 하면 '남의사' 벡터와 가까운 결과가 나오게 된다. 벡터의 위치와 거리가 실제 단어 간의 관계를 반영한다.

* [딥러닝 기반 자연어처리 기법의 최근 연구 동향](https://ratsgo.github.io/natural%20language%20processing/2017/08/16/deepNLP/): 2017년 8월 기준.
* [Cosine Similarity - 코사인 유사도](http://euriion.com/?p=548)

### Word2Vec

단어를 하나의 벡터로 임베딩하는 방법 중 하나이다. 임의의 차원(128차원 등)을 가진 벡터 공간의 한 점이 하나의 단어를 의미한다. 한 단어가 있을 때 주변에 나온 단어와의 거리를 좁히고, 주변에 안 나온 단어와의 거리는 넓히는 방식으로 학습한다.

* [쉽게 쓰여진 Word2Vec](https://dreamgonfly.github.io/machine/learning,/natural/language/processing/2017/08/16/word2vec_explained.html)
* [Word2Vec 관련 이론 정리](https://shuuki4.wordpress.com/2016/01/27/word2vec-%EA%B4%80%EB%A0%A8-%EC%9D%B4%EB%A1%A0-%EC%A0%95%EB%A6%AC/)
* [Word2Vec의 학습 방식](https://ratsgo.github.io/from%20frequency%20to%20semantics/2017/03/30/word2vec/)
* [단어들의 벡터 표현 (텐서플로우 문서 한글 번역본)](https://tensorflowkorea.gitbooks.io/tensorflow-kr/content/g3doc/tutorials/word2vec/)

#### 한국어 Word2Vec

word2vector는 bin 형식이나 tsv 형식으로 되어 있다. gensim 라이브러리를 이용해서 쉽게 로딩할 수 있다.

[Pre-trained word vectors of 30+ languages](https://github.com/Kyubyong/wordvectors)는 wikipedia database backup dump를 기반으로 만들어진 word vector으로, 30여 개 언어의 word vector를 제공한다. 사실상 한국어로 된 유일한 word vector이다. 여기서 제공하는 code를 이용해 새롭게 word vector를 만들 수도 있다. 기본으로 제공하는 model은 최대 2만개 단어만 있으므로 이 개수를 늘릴 수 있다.

```python
>>> import gensim
>>> model = gensim.models.Word2Vec.load('ko.bin') # word vector 로딩

>>> model['인공지능'] # 인공지능 word vector를 numpy array 형태로 출력
array([-0.06324194, -0.6008734 , -0.26231512,  1.3287116 , -0.32701576,
        0.5631857 , -0.7717267 ,  0.31624222, -0.02853541, -0.39608407,
(중략)
       -0.2817213 ,  0.3327664 ,  0.15192133,  0.14019588, -0.8833335 ],
      dtype=float32)

>>> model.most_similar(['한국어', '미국'], ['한국']) 
# word vector를 "한국어 + 미국 - 한국"으로 계산했을 때 가장 가까운 것. 미국의 한국어, 즉 미국의 언어를 의도함.
[('영어', 0.6886879801750183), ('일본어', 0.549891471862793), ('영문', 0.5408982038497925), 
('언어', 0.5347272157669067), ('독일어', 0.5142326951026917), ('프랑스어', 0.5100058317184448), 
('모국어', 0.47583508491516113), ('스페인어', 0.46559274196624756), 
('중국어', 0.4549825191497803), ('영어권', 0.4537474513053894)]

>>> model.n_similarity('한국', '한국어') 
# '한국' word vector와 '한국어' word vector 간의 코사인 유사도
0.76380414

>>> model.n_similarity('한국', '영어') 
# 한국-한국어 간의 similarity가 한국-영어 간의 similarity보다 큰 것에 주목.
0.08317596

# 미국과 영어와의 similarity는 낮은데 영국과 영어의 similarity는 높음. 미
국의 공용어도 영어인데 similarity가 낮게 나왔음. 
이와 같이 word2vec이 잘 학습되지 않은 사례가 있을 수 있음.
>>> model.n_similarity('미국', '영어')
0.11053801
>>> model.n_similarity('영국', '영어')
0.42289335

```
이 외 더 자세한 사용 방법은 [gensim model example](https://radimrehurek.com/gensim/models/keyedvectors.html#what-can-i-do-with-word-vectors)을 참고하면 된다.

* [한국어 Word2Vec](http://blog.theeluwin.kr/post/146591096133/%ED%95%9C%EA%B5%AD%EC%96%B4-word2vec): 한국어 word2vec 모델을 만드는 방법을 설명한 글.
* [한국어 Word2Vec 데모](http://w.elnn.kr/search/): 단어 벡터 간의 연산(덧셈, 뺄셈)을 해서 가장 가까운 단어를 찾아 주는 데모. 꽤 쓸만한 품질을 보여준다.

### Doc2Vec

한 문장이나 문단, 문서를 하나의 Vector로 임베딩하는 방법이다. Word2Vec을 확장한 개념으로, document vector가 각 문장/문단/문서에 나온 단어 vector들과 가까워지도록 학습을 시킨다. word2vec과 마찬가지로 doc2vec도 gensim에서 구현이 되어 있기 때문에 라이브러리로 바로 쓸 수 있다.

두 문장이 있을 때 그 문장에 있는 단어들의 word vector가 유사할수록 document vector도 유사하게 나온다. 예를 들어 "고양이가 길을 건넌다."와 "강아지가 길을 건넌다."에서는 고양이와 강아지의 word vector가 유사하기 때문에 document vector도 유사하게 나올 것이다. 그런데 "강아지가 길을 건넌다"와 "로봇이 길을 건넌다"에서 강아지와 로봇의 word vector는 덜 유사할 것이기 때문에 document vector도 앞선 예시보다는 덜 유사할 것이다.

* [Doc2Vec 시작하기](http://www.engear.net/wp/doc2vec-%EC%8B%9C%EC%9E%91%ED%95%98%EA%B8%B0/)
* [Word / Document embedding (Word2Vec / Doc2Vec) ](https://lovit.github.io/nlp/representation/2018/03/26/word_doc_embedding/)

## 문자 단위 인코딩

**사용하면 좋은 경우**

* 문법적인 의미를 추출할 때
  * 개체명 인식, 품사 분석 등
  * 문법적인 의미는 단어 전체가 일치하지 않더라도 일부 글자만 일치해도 추출할 수 있음
    * 예) '공부한다'가 '무엇을 하는 것'이라는 의미를 담고 있다면, '학습한다' 등 '한다'가 공통될 경우 모두 '무엇을 하는 것'이라는 것을 유추할 수 있음.
* 모르는 단어를 벡터로 인코딩해야 할 때

# 텍스트 분석 모델

텍스트는 Sequence가 있는 데이터라서 분석할 때 RNN이나 CNN이 많이 쓰인다.

## TextCNN

논문 링크: http://www.aclweb.org/anthology/D14-1181

이미지의 한 픽셀과 그 주변에 있는 픽셀을 보고 feature를 뽑아 내는 것에 착안하여, 벡터로 된 연속된 n개의 단어를 보아 feature를 뽑아 내는 방식. 문장 분류 등에 사용 가능하다. 기존 텍스트 분석은 RNN만을 사용했으나 RNN 대신 CNN도 텍스트 처리에 사용할 수 있음을 보여 주는 논문이다. 벡터는 Word2Vec을 이용할 수도 있지만 one-hot encoding을 활용할 수도 있다. 그러나 잘 만들어진 Word2Vec을 이용하는 편이 더 좋다.

한국어 자연어 처리를 할 때 CNN에서 Word2Vec만 쓰면 성능이 좋지 않고, Doc2Vec도 같이 써야 성능이 좋아진다는 연구 결과가 존재한다. ([논문 링크](www.dbpia.co.kr/Journal/ArticleDetail/NODE07203570))

* [CNN으로 문장 분류하기](https://ratsgo.github.io/natural%20language%20processing/2017/03/19/CNN/)
* [CNN을 이용한 한국어 문장 분류](http://docs.likejazz.com/cnn-text-classification-tf/)

## Seq2CNN

* 논문 링크: https://arxiv.org/abs/1805.07745

## SyntaxNet

논문 링크: https://arxiv.org/abs/1603.06042

자연어를 컴퓨터가 이해할 수 있게 하는 것을 목표로, 문장을 파싱하여 단어 간의 관계를 트리 형태로 내놓는 모델이다. 2016년에 Google이 만들었다.

* [Announcing SyntaxNet: The World’s Most Accurate Parser Goes Open Source ](https://ai.googleblog.com/2016/05/announcing-syntaxnet-worlds-most.html) ([한국어 번역](https://cpuu.postype.com/post/166917))

## Attention Mechanism

* [어텐션 매커니즘](https://ratsgo.github.io/from%20frequency%20to%20semantics/2017/10/06/attention/)


# 응용

## 문장 분류

문장을 특정한 카테고리로 분류할 수 있다. 예를 들면 스팸 문서 분류라던가, 리뷰의 긍부정 분류, 글의 주제 분류 등을 할 수 있다. 문장을 분류할 수 있으면 같은 원리로 문단이나 글도 분류할 수 있다.

* [네이버 영화 리뷰 감정 분석](http://hero4earth.com/blog/projects/2018/01/21/naver_movie_review/): gensim 라이브러리를 이용해서 Doc2Vec + CNN으로 영화 리뷰가 긍정적인지 부정적인지 판단하는 예제
* [hoho0443/classify_comment_emotion](https://github.com/hoho0443/classify_comment_emotion): Naive Bayes Classifier나 Doc2Vec을 이용하여 리뷰를 긍정, 부정으로 분류하는 예제 (한국어)

* [한국어와 NLTK, Gensim의 만남 - PyCon KR 2015](https://www.pycon.kr/2015/program/36): nltk, gensim 라이브러리로 단어를 vector화하고 문장을 분류/군집화 하는 예제
* [추천시스템이 word2vec을 만났을때  - PyCon KR 2015](https://www.pycon.kr/2015/program/58): word2vec 등으로 영화 추천 시스템을 만드는 예제


## 기계 번역

seq2seq를 활용해 기계 학습 시스템을 tensorflow를 이용해 만들 수 있다. 자세한 방법은 아래 링크에 나와 있다.

* [tensorflow/nmt](https://github.com/tensorflow/nmt):TensorFlow Neural Machine Translation Tutorial

이 것을 이용해서 챗봇(Chatbot)도 만들 수 있다. 기계 번역에서 원본 언어를 "입력 문장"으로, 번역된 언어를 "대답 문장"으로 대응하여 학습을 시키면 간단한 챗봇이 완성된다.

*[[Deep Learning] seq2seq 를 이용한 챗봇 (Neural Machine Chatbot)](http://crazia.tistory.com/entry/Deep-Learning-seq2seq-%EB%A5%BC-%EC%9D%B4%EC%9A%A9%ED%95%9C-%EC%B1%97%EB%B4%87-Neural-Machine-Chatbot): tensorflow/nmt를 기반으로 챗봇을 만든 예제


# 한국어 자연어 처리

[한국어 문법 짚고 넘어가기](https://github.com/BD-SEARCH/MLtutorial/wiki/%ED%95%9C%EA%B5%AD%EC%96%B4-%EB%AC%B8%EB%B2%95-%EC%A7%9A%EA%B3%A0-%EB%84%98%EC%96%B4%EA%B0%80%EA%B8%B0)

## 주의점

**형태소 분석이 필수**이다. 영어와 달리 한국어는 단어의 활용이 다양해서 같은 단어라도 여러 형태로 표현할 수 있다. (예: 바꾸다, 바꾸니, 바꿔, 바꿉니다, ...) 또한, 별도의 단어인 조사는 앞 단어와 붙여 쓰기 때문에 띄워쓰기만으로 단어를 구분하는 것도 불가능하다. 그나마 형태소 분석기를 통해 형태소 단위로 분석하거나, 아니면 조사를 떼어 낸 단어 단위로 분석하는 것이 바람직하다. 같은 단어라면 같은 단어로 인식하고 학습을 해야 텍스트 분석 성능이 잘 나온다.

형태소 분석기 중 가장 유명한 것은 [KoNLPy](https://konlpy-ko.readthedocs.io/ko/v0.4.3/) (Python)이나 [꼬꼬마 한글 형태소 분석기](http://kkma.snu.ac.kr/documents/) (Java)가 있다. 형태소 분석은 사전에 미리 정의된 규칙에 따라 단어를 나누고 품사를 태깅하는 방식으로 동작한다. 그래서 사전에 없는 단어는 정상적으로 형태소 분석을 하지 못할 수도 있다.

다만 데이터가 매우 많으면 형태소 분석 없이 조사 제거만 해도 잘 동작할 것이다.

## 한국어 말뭉치

한국어 말뭉치란 한국어로 된 말이나 글을 모아, 문장, 어절, 형태소 별로 분석한 데이터를 의미한다. 자연어 처리의 기본이 되는 데이터이다. 당장 Word2Vec을 만들려고 해도 상당한 양의 텍스트가 필요할텐데, 이럴 때 말뭉치를 사용할 수 있다.

주요 말뭉치로는 아래와 같은 것이 있다.

* [국립국어원 말뭉치](https://ithub.korean.go.kr/user/guide/corpus/guide1.do): 국립국어원에서 제공하는 한국어 말뭉치. 다운로드(내려받기)를 하려면 로그인(들어가기)이 필요하다.

### 참고자료

* [인공지능 씨앗 한글 말뭉치, 2007년 멈춰선 까닭](https://www.bloter.net/archives/260569): 말뭉치 개념 소개