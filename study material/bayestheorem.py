import numpy as np
import matplotlib.pyplot as plt
#prior probabilities
p_spam=0.30
p_not_spam=1-p_spam
#likehood values
likelihood=np.linspace(0.01,1,100)
#probability of free in non_spam emails
p_free_not_spam=0.20
#calculate posterior for every likelihood
posterior=(
    likelihood*p_spam
)/(
    likelihood*p_spam+p_free_not_spam*p_not_spam
)
#plot
plt.figure(figsize=(9,5))
plt.plot(
    likelihood,
    posterior,
    label="psterior probability",
    linewidth=2
    
)
plt.axhline(
    y=p_spam,
    linestyle="--",
    label="prior probability(30%)"
    
)
plt.scatter(
    [0.80],
    [0.6316],
    label="example:80% likelihood"
)
plt.xlabel("likelihood p(free|spam)")
plt.ylabel("probability of spam")
plt.title("bayes theorem represntation")
plt.legend()
plt.grid(True)
plt.show()