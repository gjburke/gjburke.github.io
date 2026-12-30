---
layout: project
name: closet-app
description: Mobile app for storing clothing and picking outfits digitally
link: github.com/gjburke/closet-app
logo: /assets/images/for-projects/closet-app/logo.svg
stack: 
 - React Native
 - React Redux Toolkit
 - TypeScript
areas:
 - Mobile
 - Software Development
year: 2025
number: 2
featured: false
---

{{ page.description }}

**Areas:** {{ page.areas | join: ", " }}

**Technologies:** {{ page.stack | join: ", " }}

I don't have any plans on continuing this project at the moment, even though it's not complete. It was a summer 2024 project.

**Status:** Incomplete, may come back if interested

---

This is going to be a fairly short technical writeup, since it's been a while since I did this project, and it's not my best work. Read the reflection, if anything.

## Overview


Taking on and off clothes takes a lot of time. And sometimes you have things you forgot about buried in your closet. I wanted to create an app that would digitize my closet, allowing me to explore different clothing combinations that I may have never before.

The app would have a scanning feature, a browser for all the different clothes, and a outfit creator that let you piece together different categories of clothing to make a cohesive outfit.

---

## Approach

### Architecture

It's built using React with Typescript, with state management using React Redux Toolkit.

### State Management

I tried to just use redux for storage, but for this type of app, it probably would've been better to have some sort of database system (local or not).

---

## Challenges

### Project Scope

It turned out that designing all the backend, frontend, and their interactions was a lot for me.

I think my approach was too simple and not though out enough for the scale of this app, which is partly why it didn't end up being finished.

---

## Results

### Outcome

I wasn't able to get to all the features I wanted to during the summer, and school work just took up too much bandwidth to really finish any of this after.

### Limitations

The redux store starts empty and has no persistence layer. The complexity of interactions that needed to be saved was not modelled well in redux either.

I definitely needed more tools (like a database system and ORM) in order to achieve what I wanted. Now that I have more experience with that due to my class, I may be able to refactor this project to something I like. 

Some interesting features to add would be:
- Adding an automatic item segmenter and classifier
- An integrated chatbot for recommending outfit combinations
- A journal of daily outfits, statistics on wear 

All of this would take a lot of time and work that I just don't have right now, though.

---

## Reflection

I'm making this document a while after the fact (about a year and a half) so I have limited insight on this.

This was my first real experience with "web" (or web adjacent) development that wasn't just straight HTML/CSS/JS. It taught me a lot about all the considerations that go into even a fairly simple application, giving me experience with tools and concepts that I've used many times after.

But I can definitely say that this project helped me understand the scale of modern apps, and how much goes into programming them. I will say that I may have been a little misguided with my development, maybe a little over my head. With that knowledge now, I may revisit it, but I have other responsibilities right now. Maybe over the summer.

Other than that though, I would say this really threw me into the fire on React and how it works. I was figuring out the foundations (hooks, state management, components, props) for the first time, which was really helpful when doing any other sort of front-end in the future. Along with that, getting used to this component-centered structure was a new type of paradigm that I remember liking a lot more than the painful HTML things I was doing. In the end, this project introduced me to frameworks and ideas that I'd have to utilize in the future.

I learned from this that I don't see myself ever really getting good at frontend development. I just find the type of work I did here a lot more monotonous. I was really trying to create this basic app so I could add segmentation models and outfit recommendation systems. But making a whole app just to make those just wasn't the move. Possibly over the summer though, I may dabble in this again (with a much more clear picture) to give myself the opportunity to add those interesting features. Not sure if it'll be worth my time though.

As you can see with this site and my subsequent projects, front end probably won't be very important for me in the future. I'll keep it light.
