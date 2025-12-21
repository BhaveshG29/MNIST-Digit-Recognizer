import numpy as np
import pandas as pd
from PIL import Image
import io


class ANN:
    def __init__(self):
        pass

    def load_data(self, data="test"):
        df = pd.read_parquet("../data/train.parquet")
        if(data=="test"):
            df = pd.read_parquet("../data/test.parquet")
        
        images = []
        for i in range(len(df)):
            b = df.at[i, "image"]["bytes"]
            img = Image.open(io.BytesIO(b)).convert("L")
            images.append(np.array(img))
        
        X = np.stack(images, axis=0) #.reshape(-1,784) #(N, 28, 28) to (N, 784). 
        y = df["label"].to_numpy() #(N,1)
        
        return X, y
    
    #One-Hot Encoding Acutal Labels
    def hot_encoded(self, labels, C=10):
        Y = np.zeros((labels.size, C))
        Y[np.arange(labels.size), labels] = 1
        return Y.T
    

    def ReLU(self, Z):
        return np.maximum(0, Z)

    def ReLU_back(self,Z):
        result = (Z>0).astype(float)
        return result

    def softmax(self, Z):
        self.Z = Z
        expZ = np.exp(self.Z - np.max(self.Z, axis=0, keepdims=True))
        denominator = np.sum(expZ, axis=0, keepdims=True)
        result = expZ/denominator
        return result

    def forward_prop(self, A_0, W_1, b_1, W_2, b_2):
        #A_0 ==> (n,N)
        Z_1 = W_1 @ A_0 + b_1 #(pxN)
        A_1 = self.ReLU(Z_1) #(pxN)

        Z_2 = W_2 @ A_1 + b_2 #(mxN)
        A_2 = self.softmax(Z_2) #(mxN)

        return A_2
    
    def convert_img(self,img):
        X = img.reshape(-1,784)/255 #From (N,28,28) to (n,N) and Normalized by dividing by 255
        return X.T

    def model(self,data="train"):
        images, labels = self.load_data(data)

        A_0 = self.convert_img(images) #(n,N)
        Y = self.hot_encoded(labels) #One-Hot Encoded True Values (m,N)
        
        N = images.shape[0]
        n = 784 #Number of Pixels (28,28) => 784
        m = 10 #Number of Labels
        p = 128 #Number of Neurons in hidden layer

        W_1 = np.random.randn(p,n) * np.sqrt(1/n) #(pxn)
        b_1 = np.zeros((p,1)) #(px1) Broadcasting
        W_2 = np.random.randn(m,p) * np.sqrt(1/p) #(m,p)
        b_2 = np.zeros((m,1)) #(mx1) Broadcasting

        epochs = 50
        alpha = 0.1 #Tested alpha = [0.01, 0.1, 1]
        
        Acc = 0
        for epoch in range(epochs):
            #Forward Prop
            Z_1 = W_1 @ A_0 + b_1 #(pxN)
            A_1 = self.ReLU(Z_1) #(pxN)

            Z_2 = W_2 @ A_1 + b_2 #(mxN)
            A_2 = self.softmax(Z_2) #(mxN)

            #Back Prop
            del_2 = (A_2 - Y) #(mxN)
            dW2 = (1/N)*(del_2 @ A_1.T) #(mxp)
            db2 = (1/N)*np.sum(del_2, axis=1, keepdims=True) #(mx1)

            del_1 = (W_2.T @ del_2) * self.ReLU_back(Z_1) #(pxN)
            dW1 = (1/N)*(del_1 @ A_0.T) #(pxn)
            db1 = (1/N)*np.sum(del_1, axis=1, keepdims=True) #(px1)
            

            #Updating Weights and Biases
            W_2 = W_2 - alpha*dW2
            b_2 = b_2 - alpha*db2

            W_1 = W_1 - alpha*dW1
            b_1 = b_1 - alpha*db1
            
            preds = np.argmax(A_2, axis=0)
            Acc = 100*np.mean((preds == labels))
            
            if(epoch==0):
                print("\nTraining...\n")
            if((epoch+1)%5 == 0):
                print(f"Epoch: {epoch+1:2d} | Accuracy: {Acc:.2f}%")
        

        
        para_tuple = (W_1, b_1, W_2, b_2)
        return para_tuple, Acc
    
    def trainer(self):
        import time 
        start = time.time()

        para_tuple,Acc = self.model()

        np.savez("../data/Precompiled.npz", W1 = para_tuple[0], b1 = para_tuple[1], W2 = para_tuple[2], b2 = para_tuple[3])

        end = (time.time() - start)/60
        
        print(f"\nFinal Training Accuracy: {Acc:.2f}%")
        print(f"Time Taken to Train: {end:.2f} minutes")



def main():
    ANN().trainer()    


if __name__ == "__main__":
    main()
    


        



