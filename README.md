# Visual Question Answering (VQA)

Machine Learning project for reproducing the model proposed in the paper  
[Visual Question Answering](https://arxiv.org/pdf/1505.00468).

---

## Introduction
The task of Visual Question Answering (VQA) involves generating a textual response
given an image and a question in natural language. This problem requires the integration
of both visual and linguistic skills on the part of the model, representing an example of a
multimodal task. The objective of this project is to reproduce the model proposed by
in the reference paper.

---

## Dataset and Preprocessing
The dataset used for this project is VQA v1.0, based on the COCO 2014 dataset.
The complete set includes 123,287 images (82,783 in the training set and 40,504 in the validation set),
accompanied by more than 750,000 questions, each associated with 10 answers annotated by real people.

Due to computational constraints related to the use of the free version of Google Colab and
storage (related to the limited memory of Google Drive storage space), we
opted to select a subset of 10,000 images. We tried to maintain the best
representativeness of the original dataset, while limiting execution times and memory usage
during model training.
The dataset is organized into two separate JSON files:
- **questions.json**: contains, for each example, the text of the question, a question ID
and the image to which it refers. This file allows each
question to be associated with the corresponding image in the COCO dataset.  
- **annotations.json**: for each question id, it provides a set of 10 answers. It also includes
additional information such as the type of answer.

The text of the questions was extracted from *questions.json* together with the reference image,
while the 10 answers provided were retrieved from annotations.json. Among these answers,
the most frequent one was automatically selected and then used as the final label for
each example.

Starting from the subset of 10,000 images selected from the original dataset, a total of 52,734 examples were extracted, each consisting of a triple: image, question, and answer.
This number reflects the fact that a single image can be associated with several different questions.

Subsequently, filtering was performed based on the frequency of responses. In
particular, only questions whose answers corresponded to one of the 1,500
most frequent responses within the dataset actually used were retained. In this way, the problem can be
converted into a multi-class classification, while reducing the noise
caused by underrepresented responses. After this selection, the dataset was reduced to
a total of 48,033 examples.

Text preprocessing involved tokenizing all questions. The text was
transformed into sequences of integers representing token indices, and each sequence was
truncated/padded to a maximum length of 20 words. Overall,
the vocabulary learned by the tokenizer contains 6,971 unique words.

As for the responses, each example was associated with a single label, chosen as
the most frequent response among the ten provided by the annotators in the original dataset. The responses
were then encoded as integers and finally transformed into one-hot vectors of length 1,500
(corresponding to the number of classes selected).

For the semantic representation of words, the pre-trained GloVe embedding model was used, which associates a vector with each word.

On the visual side, each image was pre-processed (resized to 244x244 and normalized) and passed through the VGG16 convolutional network pre-trained on the ImageNet dataset.

The activation vector of the fully connected layer was extracted from the network. This vector represents a description of the image, containing semantic information learned during training on ImageNet.
The activation vector of the fully connected layer was extracted from the network. This vector
represents a description of the image, containing semantic information learned during
training on ImageNet.

To optimize execution times and reduce computational costs during the training of
VQA models, the feature vector was calculated only once for each image and then
saved to disk. In this way, during the subsequent phases of the project, it was not necessary to
reprocess the images each time, making the workflow much more efficient and compatible
with the memory and time limitations of the platform.

The most frequently asked questions are of the type “What is...”, “How many...” and “Is there...”, reflecting
a balanced distribution between descriptive, quantitative, and binary questions. The answers
are heavily skewed toward short, high-frequency terms: over 89% of the answers
consist of a single word, with terms such as “yes,” “no,” “2,” “white,” and “man” among the most common.

![alt text](https://i.imgur.com/pPf4zVE.png)
![alt text](https://i.imgur.com/3YCybHs.png)
![alt text](https://i.imgur.com/zoHkoUR.png)


## Implemented Models

### 🔹 BoW Q + I
In this first model, questions are represented by an average of the GloVe embeddings
of the words that compose them, obtaining a fixed dense vector (Bag of Words). The
vector is then concatenated directly with the visual features of the image. The resulting input
is passed to a 1024-dimensional FC layer with a tanh activation function. Finally,
a dropout layer and an output layer with softmax are applied to the 1,500 response classes. 

### 🔹 LSTM Q + I
The second model introduces a sequential component for the question. In this case, the
tokenized sequence of the question is passed through a GloVe embedding layer and
then to an LSTM network with 512 units. In parallel, the image features are
projected into a 512-dimensional space via an FC layer. The two vectors are then
combined via element-wise multiplication. The result is processed by a
1024-dimensional FC layer, followed by dropout and final softmax.

### 🔹 Deep LSTM Q + I
In the third model, after GloVe embedding, the text sequence is processed by two cascaded LSTM layers, each with 512 units. The final vector, representing the output of the last LSTM, is transformed by a 1024-dimensional FC layer. The fusion between textual and visual representations
takes place as in the previous model by element-by-element multiplication.
The resulting vector is then processed by an FC network consisting of two consecutive layers
of 1024 units each, both followed by dropout. Finally, a softmax layer is applied for
classification. 

---

## Evaluation Strategy
Given the relatively small size of the available dataset compared to that of the paper, it was
very important to adopt a strategy that maximized the use of data for training.
For this reason, a 5-fold stratified cross-validation procedure was implemented,
with the aim of minimizing variance in the results and limiting the risk of overfitting.
For the same reason, dropout and L2 regularization were implemented.

However, the early stopping mechanism was not implemented in the code in order to
keep the number of epochs constant in all folds so that the learning curves could be compared
uniformly. The number of epochs for each model was adjusted
manually.

During each training cycle, the model was evaluated at the end of each epoch by
calculating the accuracy metric on the current fold.
At the end of cross-validation, the curves relating to the
loss function and accuracy were plotted for each model. The values shown are the averages over the 5 folds.

---

## Comparison of Models

Each model was trained several times, progressively varying certain hyperparameters in order to
improve performance and limit overfitting. Two configurations will be shown for
each model: the initial configuration, used as a starting point, and the final configuration,
which proved to be optimal at the end of the experiments.
The intermediate configurations are not reported in detail as their number and the
parameters varied differ from model to model.

- ## **BoW Q + I** 

| Parameter        | Initial Configuration | Final Configuration |
|----------------|---------------|-----------------|
| **Dropout**  | 0.35          | 0.4 |
| **Epochs** | 25          | 20 |
| **Batch size**  | 512          | 512 |
| **L2 regularization**  | Si          | No |

![alt text](https://i.imgur.com/8jhmq4P.png)

Right from the start, clear overfitting is evident: accuracy on the training set grows steadily
until it exceeds 50%, while accuracy on the validation set stabilizes early on
at around 25%, with slight fluctuations and no significant improvements. The loss function
follows a consistent trend: the loss on the training set decreases steadily,
while the loss on the validation set flattens out and shows a reversal in the
latest epochs, indicating poor generalization.

Based on these observations, the configuration was modified to counteract
overfitting. Dropout was increased, while L2 regularization was disabled
as it showed no concrete benefits in the various tests. In addition, the number of epochs was
reduced to 20 in order to stop training before the model began to
overfit the training data.

![alt text](https://i.imgur.com/5WEPCtB.png)

The graphs of the final configuration show a more balanced growth between training and validation accuracy, with a final accuracy value on the validation set close to 28%.
The loss function also appears more stable.
The final configuration is shown in the following graph.

- ## **LSTM Q + I** 

| Parameter        | Initial Configuration | Final Configuration |
|----------------|---------------|-----------------|
| **Dropout**  | 0.5          | 0.45 |
| **Epochs** | 22          | 12 |
| **Batch size**  | 256          | 256 |
| **L2 regularization**  | Si          | No |

![alt text](https://i.imgur.com/oJYAsLW.png)

The graphs confirm that the model learns quickly on the training set, but the curve on the
validation set stabilizes around 39%, showing signs of overfitting starting from the
second half of the training. The loss function also shows a loss of generalization: the
val loss stops improving after about 10 epochs and slowly begins to rise again,
while the train loss continues to decline.

![alt text](https://i.imgur.com/JokHcPZ.png)

It was decided to reduce the dropout to 0.45, as the initial value was too penalizing.
With too high a dropout, the network struggles to consolidate stable patterns,
especially with a relatively small dataset (as in this case). The batch size was
kept unchanged at 256, as it had proven adequate for the stability
of the optimization and for the memory constraints of the GPU. L2 regularization was also
kept active, as it helped to contain overfitting.

In addition, the number of epochs was reduced from 22 to 12. This was because in the initial configuration,
 the model tended to overfit after the tenth epoch.

The graphs of the final configuration show greater consistency between training and validation.
The accuracy on the validation set is close to 36%, while the val loss stabilizes
after a rapid initial improvement, without growing significantly. Although
the training accuracy is lower than in the initial configuration, the model shows
more balanced behavior and generalizes better.

- ## **Deep LSTM Q + I** 

| Parameter        | Initial Configuration | Final Configuration |
|----------------|---------------|-----------------|
| **Dropout**  | 0.5          | 0.55 |
| **Epochs** | 16          | 16 |
| **Batch size**  | 512          | 384 |
| **L2 regularization**  | Si          | Si |

![alt text](https://i.imgur.com/D4ihl3F.png)

The graphs show that accuracy on the training set grows steadily, while the validation curve stabilizes at around 26% halfway through training. The loss on the validation set shows a slight increase in the last few epochs, a sign that the model is beginning to overfit.

![alt text](https://i.imgur.com/7vyJ9JL.png)

To improve generalization ability, dropout was increased to 0.55 to
strengthen regularization. In addition, the batch size was reduced from 512 to 384 to
allow for more frequent weight updates to add more “noise.” The
number of epochs and L2 regularization were kept unchanged, as they were already suitable
for containing overfitting without overly penalizing convergence.

A more regular validation accuracy curve closer to that of training can be observed.
The loss function also shows better control, with no obvious instability in the last
epochs.

---

## Inference and Results
During the training phase, the weights of the model trained on the last fold are saved at the end,
so that a “ready-to-use” version of the model is available even after the session on Google Colab has been closed.
This allows testing and inference to be performed at a later time without having to re-run the entire training process.
The inference function implemented allows a loaded image to be tested together with a question and returns the answer predicted by the model.

The implemented inference function allows you to test an image uploaded together with a
question and return the answer predicted by the model. Furthermore, in line with what is proposed
in the reference paper, it is also possible to perform tests without an image, limiting yourself to
the question alone. In this case, the image is replaced by a null vector.

The results clearly show that the LSTM model provides the
best performance among those implemented. Next is the BoW model and finally
the Deep LSTM model. Despite its greater architectural complexity, it proved to be the least
effective, its performance attributable to the scarcity of available data compared to the capacity
of the model, which tends to overfit and generalize poorly.

The LSTM model is able to produce meaningful predictions even on new images, while the
other models (in particular the Deep LSTM model) tend to resort to frequent and
generic responses (such as “yes,” “2,” “white”) regardless of the specific content of the image or
question.