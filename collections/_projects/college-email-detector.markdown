---
layout: project
name: college-email-detector
description: Tool to detect college promotional emails in your inbox
link: github.com/gjburke/college-email-detector
logo: /assets/images/for-projects/college-email-detector/logo.svg
stack: 
 - Python
 - scikit-learn
 - Gmail API
 - NLTK
areas:
 - Machine Learning
 - Data Engineering
year: 2022
number: 0
featured: true
---

{{ page.description }}

**Areas:** {{ page.areas | join: ", " }}

**Technologies:** {{ page.stack | join: ", " }}

This project was originally worked on and off from May 2020 to August 2022. Then I refactored it a little bit and put it on github in the early Summer of 2024.

**Status:** Completed, not maintained


---

## Overview

I built this tool because I was getting an obscene amount of college promotional emails in my inbox in high school (thanks College Board). I was taking Andrew Ng's course on machine learning through Coursera, and I figured I had enough data from my own inbox to train something like the SVM spam classifier he had. So I read up on his pipeline and implemented it in Python.

The college spam detector is a tool that connects to your Gmail, reads through your emails, and tags any of them that it deems are college promotional emails.

---

## Approach

### Data

I acquired a dataset of 573 college emails and 242 regular emails. I randomly sampled the larger class to get an even split, and created an 80/20 train/val split.

### Architecture

I used the Gmail API to scrape the college promotional emails and regular emails that I had labeled from my inbox. I used the Natural Language Toolkit (NLTK) to stem those words, and create a ranking of top words. I vectorized my emails with the representation of if the email contained those top words.

Then, with those processed emails and labels, I was able to train an SVM using scikit-learn.

---

## Challenges

This was my first look into utilizing ML for a specific purpose. So there were many challenges learning the new libraries and paradigms I was working with.

### Gmail API

I wasn't familiar with how API calls worked, so I had to figure out tokens, permissions, and the Gmail API functionality. 

### Real-world Data

I had taken Andrew Ng's machine learning course on coursera, but had not applied some of this to my own data or my own applications. So figuring out how to get that data, normalize it, and get it ready for a model was a key challenge.

---

## Results

### Outcome

<!-- MODIFY: Add the missing period and check whether "college-adjacent" matches the labeling criteria. -->
The SVM model was utilized in the overall application, in which the user connected their Gmail, decided the label name for college emails, and had the model scan their Gmail to label any college-adjacent emails.

I experimented with different kernels and vector/dictionary sizes, achieving validation metrics of: 

| Metric | Result |
|---|---:|
| Accuracy | 97.94% |
| Precision | 100% |
| Recall | 95.56% |
| F1 | 97.73% |

### Limitations

This was a fairly small dataset, so it may not generalize past just my inbox. Incorporating more college emails and a larger variety of negative results would help, especially with college-related emails that aren't spam.

---

## Reflection

This was essentially my first time actually applying machine learning to solve a problem of my own. 

Over the past year or so before this project, I had been learning theory and implementing some algorithms/models through the ML Coursera course with Andrew Ng. That course gave me a solid foundation of ML training and test principles, and some basic understanding of these models and how they work.

With this being the first real time I did this, I gained a lot of foundational experience with each step of model development and implementation. From collecting and preprocessing data to building out the API calls from the model results, the foundations were laid.

*I remember the first time that my model actually returned good validation results and worked on my own data. I think that feeling of satisfaction, knowing that I can actually utilize this technology to solve problems: that's what hooked me. Probably similar to an engineer seeing his robotic arm pick something up for the first time.*