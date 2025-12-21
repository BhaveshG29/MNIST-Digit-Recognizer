import numpy as np
from ANN_lib import ANN
import matplotlib.pyplot as plt
from matplotlib.image import imread


a = ANN()

def lines():
    print("")
    for _ in range(20):
        print("==", end="")
    print("\n")

#Asking User to Cached data or not 
precompile = input("Enter YES if you want you use precompiled data:").lower()

if(precompile=="yes" or precompile=="y"):
    pass

else:
    a.trainer()
    lines()

#Loading the Parameters Data
params = np.load("../data/Precompiled.npz")

W_1 = params["W1"]
b_1 = params["b1"]
W_2 = params["W2"]
b_2 = params["b2"]

#Asking the User if to use MNIST Testing Dataset or not
test_data = input("Enter Yes to use MNIST Test Dataset:").lower()

if(test_data=="yes" or test_data=="y"):
    images, labels = a.load_data()
    
    A_0 = a.convert_img(images) #(784, M) M=10000
    
    A_2 = a.forward_prop(A_0, W_1, b_1, W_2, b_2) #(10,M)

    preds = np.argmax(A_2, axis=0)

    Acc = 100 * np.mean((preds == labels))
    
    
    lines()
    print(f"\nTesting Accuracy: {Acc:.2f}%\n")
    
    run = True
    while run:
        idx = int(input("Enter Image Index Between 0-9999:"))
        
        if(idx<0 or idx>9999):
            run = False
        else:
            img = images[idx,:,:]
            Y_true = labels[idx]
            Y_pred = preds[idx]
            
            print(f"Actual Digit is {Y_true}")
            print(f"Predicted Digit is {Y_pred}\n")
            plt.title(f"Digit-{Y_true}", fontweight="bold", fontsize=25)
            plt.imshow(img, cmap="gray")
            plt.show()










