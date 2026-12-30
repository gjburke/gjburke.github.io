---
layout: project
name: finishing-involvement-bot
description: Site to match UIUC students to relevant RSOs using neural networks
link: github.com/gjburke/finishing-involvement-bot
logo: /assets/images/for-projects/finishing-involvement-bot/logo.svg
stack: 
 - Python
 - Flask
 - Keras
 - SQLite
 - HTML/CSS/JS
areas:
 - Neural Networks
 - Web Development
year: 2024
number: 1
featured: true
---

{{ page.description }}

**Areas:** {{ page.areas | join: ", " }}

**Technologies:** {{ page.stack | join: ", " }}

I started this project in the second semester of my Freshman year (Feb 2024), and finished it during the start of the Summer of 2024.

**Status:** Completed, [deployed](https://finishing-involvement-bot.onrender.com/), not maintained

---

## Overview

At the time, UIUC did not have a great way of searching for clubs, except for a once-a-year fair where all paying clubs set up a booth. I worked on a team through the Project: Code student org in order to provide an interface for students to find their best club matches according to their interests.

The UIUC Involvement Bot is a website that recommends clubs at the University of Illinois Urbana-Champaign to students based off of their interests. Students input what type of clubs they are looking for, and the website uses two neural networks and a database of clubs to match the category and intensity level that the user wants. Those matches are then displayed to the user.

---

## Approach

### Data

In order to train the models, we created a dataset of all the general club categories that we could find at UIUC. Then, as a group, we wrote prompts that would classify into each of those categories as well as "intensity levels" (how involved/committed you have to be for the club). We trained across ten categories and three intensity levels.

The prompt-label pairs were separated into an 80/20 split:

- Category: 2,339 training and 585 validation
- Intensity: 1,087 training and 272 validation

### Architecture

The whole application is driven by two neural network models: a bidirectional LSTM for classifying the category of the club described by the user's request, and an LSTM for the intensity level of the club.

Once we had all of these prompts and associated category and intensity level, we vectorized the prompts so they could be fed into a neural network.

In the Flask backend, we vectorize the user's request and run our models on it to get the category and intensity level. We use this classifications to filter and rank the relevance of different clubs within a backend database.

---

## Challenges

### Finishing the Project

This project started out with a group of around 14 people, but had to be completed on my own. With around a month left in the semester, the project manager went MIA, and the project fell dormant. I wanted to finish it because I thought it was interesting, so I took it upon myself to do it during the summer.

The rest of the team had completed most of the frontend and data collection, while the team I was on had started working on the Flask API and model training. I finished the model training independently, as well as integrating it into the backend and connecting the whole app together.

### Data Collection

At the time, the team was working on relatively little given data. So the project manager had resorted to each of us assigned to add a subset of clubs, a description, and their ground truth labels. This resulted in relatively little data, and defintiely something that was not sustainable.

In order to move toward a good proof of concept, I did a lot more hand-writing of descriptions and researching of different clubs. I also attempted some syntehtic generation of possible descriptions with relatively early LLMs, with heavy review of the output.

---

## Results

### Outcome

I conducted many different tests of different neural network architectures and layer types, achieving accuracies of 89.4% and 95.6% for the category and intensity level models, respectively.

These ultimately ranked 136 relevant clubs that covered all 30 cateogry and intensity combinations.

### Limitations

The main limitation of the final implementation is scaling. Essentially all the data was hand-researched, hand-classified, hand-picked. Even with better synthetic generation, there is a lot of room for bias to creep in. Along with that, having to maintain a classification and description for all the clubs at UIUC by hand would not be scalable, especially if this would expand to more clubs.

If I were to approach this problem again, I would look into partnering with the school to gain access to their API or databases for student organizations. By having information like the org name and description, we could have something like keyword match, embedding similarity, or a combination of similar techniques to rank them. 

---

## Reflection

This was one of the first "full applications" that I made incorporating machine learning, as small as it was. It introduced me to backend/frontend, requests, APIs. It also was my first experience working in a software team (unfortunately not a great experience though).

Starting with the technical side, this was the first time I felt I had been on all aspects of an application. I worked on developing the model from start to finish, the frontend interactions, and the backend endpoints. It was a great experience to get some beginner experience with all of these aspects, and help me find out that I liked working in the backend and model side much more.

On a more personal note, this project really tested my resilience. I was introduced to a lot of new concepts and experiences, and had to work through and with them. Learning how to work well with my teammates and taking the lead when I needed was impactful. Having to take ownership of the project when the team lead left really made me realize I actually enjoy this stuff. And it was one of the contributing factors to me becoming a project manager the next year.

This project, although tough at times, was a great beginning to what I hope will be a life of continued learning and exploration of the aspects of building useful applications with artificial intelligence.