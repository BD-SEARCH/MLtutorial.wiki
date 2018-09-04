
# 인공지능, 딥러닝

## Tensorflow
공식 홈 페이지: https://www.tensorflow.org/

딥러닝에 가장 많이 쓰이는 라이브러리. Keras API나 scikit-learn 호환 API도 제공한다.

## Keras
공식 홈 페이지: https://keras.io/

딥러닝 모델을 직관적으로 설계할 수 있게 해 주는 라이브러리. High-Level API를 제공하기 때문에 모듈화가 잘 되어 있고 사용하기 쉽다. 내부적으로 Tensorflow나 Theano 등의 딥러닝 전용 엔진으로 구동된다.

참고 가능한 자료
* [Tensorflow의 Keras 튜토리얼](https://www.tensorflow.org/tutorials/keras/)이미지 분류, 텍스트 분류, 회귀분석 등 
* [(블록과 함께하는) 파이썬 딥러닝 “케라스” 기초](https://tykimos.github.io/lecture/)

## Scikit-Learn  
공식 홈 페이지: http://scikit-learn.org/

Classification(SVM, kNN, Decision Tree 등), Regression, Clustering(K-Means 등)을 비롯하여 주요 머신러닝 기법들이 전부 구현되어 있는 라이브러리. 간단한 인공신경망도 구현되어 있다. Tensorflow 등장 이전에 가장 많이 쓰였던 기계학습 라이브러리로 tensorflow에도 scikit-learn과 호환되는 API를 제공한다.

# 수학/과학

## Scipy, Numpy
공식 홈 페이지: https://scipy.org/

수학, 과학, 공학에 많이 쓰이는 기능을 모아 둔 라이브러리. 행렬/배열 처리에 많이 쓰이는 numpy, 과학 계산에 많이 쓰이는 scipy를 비롯해 다양한 라이브러리로 구성되어 있다.

* [Numpy](http://numpy.org/): 행렬/배열을 처리하는 라이브러리. 내부적으로 C코드를 이용해 처리해서 속도가 빠르다. 배열/행렬 관리, 푸리에 변환, 산술/수학 연산, 선형대수 등을 할 수 있다.
* [Scipy](https://scipy.org/scipylib/index.html): 과학 연산을 위한 라이브러리. 고급 수학 함수, 수치적 미적분, 미분방정식, 최적화, 신호 처리 등 수학과 과학, 공학에 필수적인 연산을 제공한다. 데이터를 담는 용도로 Numpy를 사용한다. Numpy에서 할 수 없는 복잡한 연산을 처리할 수 있다.
* [Matplotlib](https://matplotlib.org/): 도표를 그리기 위한 라이브러리. 복잡한 그래프와 도표를 쉽게 그릴 수 있게 해 준다.
* [IPython](https://ipython.org/): Python Shell 중 하나로 사용하기 편리하다. Jupyter에서 내부적으로 IPython을 사용한다.
* [SymPy](https://www.sympy.org/en/index.html): 기호 수학을 하기 위한 라이브러리. 즉, 수치해석적 방법으로 식을 계산하는 것이 아니라 사람이 손으로 풀듯이 식을 계산하는 라이브러리이다.
* [Pandas](https://pandas.pydata.org/): 데이터 분석을 위한 라이브러리

이 중에서 특히 Numpy가 많이 쓰인다. Tensorflow나 Scikit-Learn 등 기계학습 라이브러리에서도 행렬 입출력을 위해 Numpy를 사용한다. 단순히 숫자를 담고 있는 배열일 경우 Numpy를 쓰면 Python List보다 속도도 빠르고 기능도 많아 편리하다.

# 이미지 처리

## OpenCV

공식 홈 페이지: https://opencv.org/

컴퓨터 비전에 사용되는 수많은 수식이나 기능을 구현해 놓은 라이브러리이다. 색 공간 변환(RGB, YCbCr 등)이나 물체 트래킹, 이미지 필터 적용 등 수많은 기능이 구현되어 있다. 간단하게 이미지의 윤곽선을 뽑아내거나 색을 반전시키는 등 이미지 편집 소프트웨어에서 지원하는 필터는 거의 다 제공한다. C++으로 된 라이브러리이나 C, Python, Java 등에서 사용할 수도 있다.

## Pillow

공식 홈 페이지: https://pillow.readthedocs.io/en/latest/

Python에서 다양한 이미지를 다룰 수 있게 해 주는 라이브러리. 이미지를 메모리에 올리고, 이미지 파일 형식이나 메타데이터 등을 변경할 수 있다. OpenCV와 달리 이미지를 변경하는 기능은 간단하게만 제공한다.

Pillow로 이미지를 로딩하면 RGB 값을 배열을 통해 접근할 수 있다. 이미지를 로딩해서 RGB 값을 추출할 때 많이 사용한다. 그래서 다른 인공지능 라이브러리 등이 내부적으로 Pillow를 사용하는 경우가 많다.

# 텍스트 처리


## gensim

공식 홈 페이지: https://radimrehurek.com/gensim/

자연어 처리에 많이 사용되는 라이브러리. 단어를 벡터 공간에 나타내는 Vector Embedding, 글의 주제를 추출하는 Topic Embedding 기능을 제공한다.  단순히 단어를 벡터로 변환하는 것 뿐만 아니라 단어 간의 유사성 추출, 문장에서의 주제어 추출 등 다양한 처리가 가능하다. 자연어 처리는 Tensorflow보다 사용하기 쉽다.
