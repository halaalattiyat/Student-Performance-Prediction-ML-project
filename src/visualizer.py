import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def plot_feature_importance(model, feature_names):
    importances = model.feature_importances_
    feat_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
    feat_df = feat_df.sort_values(by='Importance', ascending=False)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Importance', y='Feature', data=feat_df, palette='magma')
    plt.title("The most important student behaviors that affect the final grade")
    plt.tight_layout()
    plt.savefig('results/feature_importance.png')
    plt.show()

def plot_model_comparison(results):
    names = list(results.keys())
    accuracies = [res['accuracy'] for res in results.values()]
    
    plt.figure(figsize=(10, 5))
    sns.barplot(x=names, y=accuracies, palette='viridis')
    plt.title("Comparing the accuracy of different models")
    plt.ylim(0, 1)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('results/model_comparison.png')
    plt.show()