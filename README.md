# Visual Question Answering (VQA)

Progetto di **Machine Learning** per la riproduzione del modello proposto nel paper  
[Visual Question Answering]

---

## Introduzione
Il compito della Visual Question Answering (VQA) prevede la generazione di una risposta testuale
data un’immagine e una domanda in linguaggio naturale. Questo problema richiede l’integrazione
di competenze sia visive che linguistiche da parte del modello, rappresentando un esempio di task
multimodale. L’obiettivo di questo progetto consiste nella riproduzione del modello proposto da
nel [paper](https://arxiv.org/pdf/1505.00468)   di riferimento.

---

## Dataset e Preprocessing
Il dataset utilizzato per questo progetto è la versione VQA v1.0, basata sul dataset COCO 2014.
Il set completo include 123.287 immagini (82.783 nel training set e 40.504 nel validation set,
accompagnate da più di 750.000 domande, ciascuna associata a 10 risposte annotate da persone
reali.

Per vincoli computazionali legati all’utilizzo della versione gratuita di Google Colab e di
archiviazione (legati alla memoria limitata dello spazio di archiviazione di Google Drive), si è
optato per la selezione di un sottoinsieme di 10.000 immagini. Si è cercato di mantenere la miglior
rappresentatività del dataset originale, pur contenendo i tempi di esecuzione e l’occupazione della
memoria durante l’addestramento dei modelli.
Il dataset è organizzato attraverso due file in formato JSON distinti:
- **questions.json**: contiene, per ciascun esempio, il testo della domanda, un id della domanda
(question id) e dell’immagine a cui si riferisce. Questo file permette di associare ogni
domanda all’immagine corrispondente nel dataset COCO.  
- **annotations.json**: per ogni question id, fornisce un insieme di 10 risposte. Include anche
informazioni aggiuntive come il tipo di risposta.

Da *questions.json* è stato estratto il testo delle domande insieme all’immagine di riferimento,
mentre da annotations.json sono state recuperate le 10 risposte fornite. Tra queste risposte,
è stata selezionata automaticamente quella più frequente, utilizzata poi come label finale per
ciascun esempio.

A partire dal sottoinsieme di 10.000 immagini selezionate dal dataset originale, sono stati
estratti in totale 52.734 esempi, ciascuno composto da una tripla: immagine, domanda e risposta.
Questo numero riflette il fatto che una singola immagine può essere associata a più domande
diverse.

Successivamente, è stato effettuato un filtraggio basato sulla frequenza delle risposte. In
particolare, sono state mantenute solo le domande la cui risposta corrisponde a una delle 1.500
risposte più frequenti all’interno del dataset effettivamente utilizzato. In questo modo si può
convertire il problema in una classificazione multi-classe, riducendo allo stesso tempo la rumor-
osità dovuta a risposte poco rappresentate. Dopo questa selezione, il dataset è stato ridotto a
48.033 esempi complessivi.

Il preprocessing testuale ha previsto la tokenizzazione di tutte le domande. Il testo è stato
trasformato in sequenze di interi che rappresentano gli indici dei token, e ogni sequenza è stata
troncata/completata tramite padding a una lunghezza massima di 20 parole. Complessivamente,
il vocabolario appreso dal tokenizer contiene 6.971 parole uniche.

Per quanto riguarda le risposte, ogni esempio è stato associato a una sola label, scelta come
la risposta più frequente tra le dieci fornite dagli annotatori nel dataset originale. Le risposte
sono quindi state codificate come interi e infine trasformate in one-hot vector di lunghezza 1.500
(corrispondente al numero di classi selezionate).

Per la rappresentazione semantica delle parole, è stato utilizzato il modello di embedding
GloVe preaddestrato, che associa ad ogni parola un vettore.

Sulla parte visiva, ogni immagine è stata preprocessata (ridimensionata a 244x244 e normal-
izzata) e passata attraverso la rete convoluzionale VGG16 preaddestrata sul dataset ImageNet.
Dalla rete è stato estratto il vettore di attivazione del livello fully connected. Questo vettore
rappresenta una descrizione dell’immagine, contenente informazioni semantiche apprese durante
il training su ImageNet.

Per ottimizzare i tempi di esecuzione e ridurre i costi computazionali durante il training dei
modelli VQA, il vettore delle feature è stato calcolato una sola volta per ciascuna immagine e poi
salvato su disco. In questo modo, durante le fasi successive del progetto, non è stato necessario
riprocessare le immagini ogni volta, rendendo il flusso di lavoro molto più efficiente e compatibile
con i limiti di memoria e tempo della piattaforma.

Le domande più frequenti sono di tipo "What is...", "How many..." e "Is there...", che ri-
flettono una distribuzione bilanciata tra domande descrittive, quantitative e binarie. Le risposte
risultano fortemente sbilanciate verso termini brevi e ad alta frequenza: oltre l’89% delle risposte
è costituito da una sola parola, con termini come “yes”, “no”, “2”, “white” e “man” tra i più comuni.

![alt text](https://i.imgur.com/pPf4zVE.png)
![alt text](https://i.imgur.com/3YCybHs.png)
![alt text](https://i.imgur.com/zoHkoUR.png)


## Modelli Implementati

### 🔹 BoW Q + I
In questo primo modello, le domande vengono rappresentate con una media degli embedding
GloVe delle parole che le compongono, ottenendo un vettore denso fisso (Bag of Words). Il
vettore viene poi concatenato direttamente con le feature visive dell’immagine. L’input risultante
viene passato a un layer FC di dimensione 1024 con funzione di attivazione tanh. Viene infine
applicato un layer di dropout e un output layer con softmax sulle 1.500 classi di risposta. 

### 🔹 LSTM Q + I
Il secondo modello introduce una componente sequenziale per la domanda. In questo caso, la
sequenza tokenizzata della domanda viene passata attraverso un layer di embedding GloVe e
successivamente a una rete LSTM con 512 unità. In parallelo, le feature dell’immagine vengono
proiettate in uno spazio di dimensione 512 tramite un layer FC. I due vettori vengono poi
combinati tramite moltiplicazione elemento per elemento. Il risultato viene elaborato da un
layer FC di dimensione 1024, seguito da dropout e softmax finale.

### 🔹 Deep LSTM Q + I
Nel terzo modello, dopo l’embedding GloVe, la sequenza testuale viene processata da due layer
LSTM in cascata, ciascuno con 512 unità. Il vettore finale, rappresentante l’output dell’ultimo
LSTM, viene trasformato da un layer FC a 1024 dimensioni. La fusione tra rappresentazioni
testuali e visive avviene come nel modello precedente tramite moltiplicazione elemento per ele-
mento. Il vettore risultante viene poi elaborato da una rete FC composta da due layer consecutivi
da 1024 unità ciascuno, entrambi seguiti da dropout. Infine, si applica un layer softmax per la
classificazione. 

---

## Strategia di Valutazione
Data la dimensione relativamente ridotta del dataset a disposizione rispetto a quello del paper, è
stato molto importante adottare una strategia che massimizzasse l’utilizzo dei dati per il training.
Per questo motivo è stata implementata una procedura di cross-validation stratificata a 5 fold,
con l’obiettivo di ridurre al minimo la varianza nei risultati e contenere il rischio di overfitting.
Per lo stesso motivo sono stati implementati dropout e regolarizzazione L2.

Invece nel codice non è stato implementato il meccanismo di early stopping, al fine di man-
tenere costante il numero di epoche in tutti i fold in modo da poter confrontare in maniera
uniforme le curve di apprendimento. Il numero di epoche per ciascun modello è stato regolato
manualmente.

Durante ogni ciclo di addestramento, il modello è stato valutato alla fine di ogni epoca cal-
colando la metrica di accuracy sul fold corrente.
Al termine della cross-validation, per ogni modello sono state tracciate le curve relative alla
funzione di loss e all’accuracy. I valori mostrati sono le medie sui 5 fold.

---

## Confronto dei Modelli

Ogni modello è stato addestrato più volte, variando progressivamente alcuni iperparametri al fine
di migliorarne le prestazioni e contenerne l’overfitting. Verranno mostrate due configurazioni per
ciascun modello: la configurazione iniziale, usata come punto di partenza, e la configurazione
finale, risultata ottimale al termine delle sperimentazioni.
Le configurazioni intermedie non vengono riportate in dettaglio in quanto il loro numero e i
parametri variati differiscono da modello a modello.

- ## **BoW Q + I** 

| Parametro        | Configurazione iniziale | Configurazione finale |
|----------------|---------------|-----------------|
| **Dropout**  | 0.35          | 0.4 |
| **Epoche** | 25          | 20 |
| **Batch size**  | 512          | 512 |
| **Regolarizzazione L2**  | Si          | No |

![alt text](https://i.imgur.com/8jhmq4P.png)

Sin da subito si nota un chiaro overfitting: l’accuratezza sul training set cresce in modo
costante fino a superare il 50%, mentre quella sul validation set si stabilizza precocemente
attorno al 25%, con leggere oscillazioni e senza miglioramenti significativi. La funzione di
loss segue un andamento coerente: la perdita sul training set diminuisce costantemente,
mentre la perdita sul validation set si appiattisce e mostra un’inversione di tendenza nelle
ultime epoche, indice di una scarsa generalizzazione.

Sulla base di queste osservazioni, la configurazione è stata modificata per contrastare
l’overfitting. Il dropout è stato aumentato, mentre la regolarizzazione L2 è stata disat-
tivata poiché non mostrava benefici concreti nei vari test. Inoltre, il numero di epoche è
stato ridotto a 20, così da interrompere l’addestramento prima che il modello iniziasse a
sovradattarsi ai dati di training.

![alt text](https://i.imgur.com/5WEPCtB.png)

Nei grafici della configurazione finale si osserva una crescita più equilibrata tra accuracy di
training e validation, con un valore finale di accuratezza sul validation set vicino al 28%.
Anche la funzione di loss appare più stabile.

- ## **LSTM Q + I** 

| Parametro        | Configurazione iniziale | Configurazione finale |
|----------------|---------------|-----------------|
| **Dropout**  | 0.5          | 0.45 |
| **Epoche** | 22          | 12 |
| **Batch size**  | 256          | 256 |
| **Regolarizzazione L2**  | Si          | No |

![alt text](https://i.imgur.com/oJYAsLW.png)

I grafici confermano che il modello apprende rapidamente sul training set, ma la curva sul
validation set si stabilizza intorno al 39%, mostrando segni di overfitting a partire dalla
seconda metà del training. Anche la funzione di loss evidenzia una perdita di generaliz-
zazione, la val loss smette di migliorare dopo circa 10 epoche e inizia lentamente a risalire,
mentre la train loss continua a calare.

![alt text](https://i.imgur.com/JokHcPZ.png)

Si è deciso di ridurre il dropout a 0.45 visto che il valore iniziale risultava troppo pe-
nalizzante. Con un dropout troppo elevato la rete fatica a consolidare pattern stabili,
soprattutto con un dataset relativamente piccolo (come in questo caso). Il batch size è
stato mantenuto invariato a 256, in quanto si era dimostrato adeguato per la stabilità
dell’ottimizzazione e per i vincoli di memoria della GPU. Anche la regolarizzazione L2 è
stata mantenuta attiva, poiché contribuiva a contenere l’overfitting.

Inoltre, è stato ridotto il numero di epoche da 22 a 12. Questo perchè nella configurazione
iniziale il modello tendeva a sovradattarsi dopo la decima epoca.

Nei grafici della configurazione finale si osserva una maggiore coerenza tra training e vali-
dation. L’accuratezza sul validation set si avvicina al 36%, mentre la val loss si stabilizza
dopo un rapido miglioramento iniziale, senza più crescere in modo significativo. Anche se
l’accuratezza di training è più bassa rispetto alla configurazione iniziale, il modello mostra
un comportamento più equilibrato e generalizza meglio.

- ## **Deep LSTM Q + I** 

| Parametro        | Configurazione iniziale | Configurazione finale |
|----------------|---------------|-----------------|
| **Dropout**  | 0.5          | 0.55 |
| **Epoche** | 16          | 16 |
| **Batch size**  | 512          | 384 |
| **Regolarizzazione L2**  | Si          | Si |

![alt text](https://i.imgur.com/D4ihl3F.png)

Dai grafici si osserva che l’accuratezza sul training set cresce stabilmente, mentre la curva
di validazione si stabilizza intorno al 26% già a metà addestramento. La loss sul validation
set mostra una lieve risalita nelle ultime epoche, segno che il modello inizia a sovradattarsi.

![alt text](https://i.imgur.com/7vyJ9JL.png)

Per migliorare la capacità di generalizzazione, il dropout è stato aumentato a 0.55 per
rafforzare la regolarizzazione. Inoltre, il batch size è stato ridotto da 512 a 384 per per-
mettere aggiornamenti dei pesi più frequenti per aggiungere una maggior "rumorosità". Il
numero di epoche e la regolarizzazione L2 sono stati mantenuti invariati, poiché già adatti
a contenere l’overfitting senza penalizzare troppo la convergenza.

Si osserva una curva di accuracy di validazione più regolare e vicina a quella di training.
Anche la funzione di loss mostra un miglior controllo, senza instabilità evidenti nelle ultime
epoche.

---

## Inferenza e Risultati
Durante la fase di training, alla fine vengono conservati i pesi del modello addestrato sull’ultimo
fold, in modo da avere una versione “pronta all’uso” del modello anche dopo la chiusura della
sessione su Google Colab. Ciò consente di effettuare test e inferenze in un secondo momento
senza dover rieseguire l’intero processo di addestramento.

La funzione di inferenza implementata consente di testare un’immagine caricata insieme a una
domanda e restituendo la risposta predetta dal modello. Inoltre, in linea con quanto proposto
anche nel paper di riferimento, è possibile effettuare test anche senza immagine, limitandosi alla
sola domanda. In questo caso l’immagine viene sostituita da un vettore nullo.

I risultati ottenuti mostrano chiaramente che il modello LSTM è quello che fornisce le
prestazioni migliori tra quelli implementati. A seguire si posiziona il modello BoW e infine
il modello Deep LSTM. Nonostante la maggiore complessità architetturale, si è rivelato il meno
efficace, le sue prestazioni sono attribuibili alla scarsità di dati disponibili rispetto alla capacità
del modello, che tende a sovradattarsi e a generalizzare male.

Il modello LSTM riesce a produrre predizioni sensate anche su immagini nuove, mentre gli
altri modelli (in particolare il modello Deep LSTM) tendono a ricorrere a risposte frequenti e
generiche (come “yes”, “2”, “white”) indipendentemente dal contenuto specifico dell’immagine o
della domanda.
