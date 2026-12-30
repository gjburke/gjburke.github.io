---
layout: project
name: boview
description: Package for cattle weight prediction from RGB-D images
link: github.com/gjburke/boview
logo:
stack:
  - Python
  - OpenCV
  - Ultralytics
  - scikit-learn
areas:
  - Computer Vision
  - ML Engineering
year: 2026
number: 4
featured: True
---

BOvine VIsion for Estimating Weight. {{ page.description }}

![BoViEW pipeline visualization](/assets/images/for-projects/boview/boview-inspector.gif)

**Areas:** {{ page.areas | join: ", " }}

**Technologies:** {{ page.stack | join: ", " }}

My research with I-DigitAL surrounding this project began Jan 2025. 
Development for this project took place durind the Fall 2026 semester, from Sep 2026 to Dec 2026.

**Status:** Completed MVP, the associated paper can be found [here](https://agrifood.press/proceedings/EPA/2026/epa.2026.00090/)

---

## Overview

The idea for this project started within my own research in the I-DigitAL Lab at the University of Illinois Urbana-Champaign. My research is about building an end-to-end, robust pipeline for measuring cattle weight from overhead RGB-D imaging. That is, we have an RGB-Depth camera that captures color and depth frames overhead of cattle walking through a chute, and we use those images to predict the weight of the cattle.

During my research, I realized that I was reusing a lot of training scripts given to me by other lab team members. In addition, I found that I was reusing a lot of my own scripts for combining and splitting data, working with data conversions, and overall evaluation. So I wanted to build a centralized library for researchers to use in training and testing of the pipeline.

I decided to structure my python package based on the three components (pipeline, tools, visualization) that made up the core of what I wanted my package to do.

---

## Approach

### Pipeline

![Paper pipeline specification](/assets/images/for-projects/boview/pipeline.png)

From the RGB-D images, we can segment relevant portions of the cattle (all of its body, cutting off at the neck and tail) and utilize the depth values there to model its body. We then extract features of this measured data (different heights, lengths, surface area, volume) and use it in a model to predict the weight of the cattle. 

### Data Tools

There are both library functions and and CLI interface for the following tools:

- Convert a folder of depth images into normalized height images
- Combine and randomly split datasets to train/val/test sets
- Train an Ultralytics YOLO model based on a given base model and dataset
- Evaluate the timings and metrics for the pipeline over a run of color and depth images

### Visualization

For the visualization, I approached it as a tool for demonstrating what the pipeline could do, and a way to analyze specific frames. We let a user select the input color and depth images, processed each step of the pipeline, and displayed the relevant details at each step.

![Paper pipeline specification](/assets/images/for-projects/boview/visualization.png)

---

## Challenges

### Deciding What to Include

As I started planning out this project, my scope began to increase dramatically. I wanted this pipeline to be fully integrated into hardware, ready for testing. I wanted a perfect package design built for seamless extensibility. I wanted a full suite of tools and visualizations so that all development could go through this one pipeline.

But after discussing more with Professor Woodley, he convinced me that I should start off with a minimum viable product (MVP) as the goal, and then expand from there. So instead of trying to get as complex as possible as fast as possible, I took the core elements needed for each of the three main components: the frame-level pipeline, development tools, and visualization.

### Addressing Frame Quality

RGB-D imaging provides useful depth-derived information for morphometric analysis, but improper animal positioning, missing depth values, color-depth misalignment, segmentation artifacts, and variable animal orientation can affect feature extraction. These issues were appearing in my data and impacting performance.

**Filtering**

Frames were excluded when the intersection over union (IoU) between the RGB and height masks was below 0.85 or when more than 2% of the pixels within the height mask had zero depth. This helped filter out misaligned frames and frames with corrupted data.

**Post-processing**

Because of the polygon shape of segmentation prediction, there were some jagged edges and artifacts present. So using erosion and dilation with respect to the height values, we were able to refine masks to better fit the body and not have holes. Zero-depth pixels inside the refined masks were interpolated using the Telea inpainting algorithm, helping limit issues with downstream feature extraction.

These steps helped standardize frame-level inputs before feature extraction and weight prediction, causing a 4.5% reduction in RMSE.

### Connecting the Stages

When I was done implementing each of the stages of the pipeline, I realized I had to implement how they would string together. I had an idea of each stage having an input/output “contract”, but was struggling on how to actually implement that.

I figured that I could implement a stage class, and have some way to define the type of mutation, or input and output it has. But with how much each stage varied (postprocessing could filter out frames, modeling just output the weight, some didn’t change the pictures but just the masks) I decided that designing a single class would be premature.

Instead, I opted for a more data-centered approach. The PipelineFrame object consisted of all the relevant data you’d need (color and depth frames and masks, filtering statistics, weight, metrics, etc) and was a shared object contract that each stage updated. The pipeline simply loaded the frames with a user-input camera height, created the PipelineFrame with that data, and called each of the stages, checking if the frame was ever rejected at each stage.

---

## Results

### Outcome

I was able to capture the core components of my research work into a viable MVP designed for researchers to use.

Further documentation of the pipeline can be found here: <https://gjburke.github.io/boview/>

### Weight Prediction

The frame-level weight prediction dataset included 392 feature records, split into 276 training, 59 validation, and 57 testing records. Each record included the extracted morphometric features and the corresponding body weight measured during the same handling event.

On the original frame-level test set, the random forest achieved an RMSE of 15.15 kg, a MAPE of 2.66%, and R² = 0.951.

### Limitations

**Deployment**

The current pipeline serves as an RGB-D measurement module under controlled imaging conditions. Dataset preparation involved manual frame selection, and the workflow assumes that animal identities and run boundaries are known. Fully autonomous deployment would require automatic animal detection and identification, run detection, and validation under a broader range of imaging conditions.

**Extensibility**

Right now there is a shared data type that is used throughout the pipeline, but each of the stages themselves are fairly bespoke. This limits extensiblity, since there isn't a framework in place to allow researchers to easily implement their own stages and assemble their own pipelines. Finding a good contract for Stage and Pipeline classes would be a good starting point to have this be more extensible and allowing researchers to easily integrate their own logic.

---

## Reflection

### Designing for Researchers

Most of my early projects were just trying to figure out if something worked. This project was different, instead focusing on the design and communication of the code, and what it does for the user and maintainers. Designing the tools and visualizations (which used the pipeline’s functions) after I designed the pipeline was eye-opening into how the package would be used in practice, and actually led to some interface changes.

I needed to make sure that my package could be used by researchers who could contribute further to my work, or just wanted to understand it. That’s why I built the CLI interface, for people who have enough technical experience but may not want to fully dive into the pipeline documentation and package interface. Throughout development, during the pipeline I was thinking “how would a developer understand each of these functions and how they relate?” and for the tools I was thinking “how would a researcher want to use this, and how can I make it easy?”.

I hadn’t really designed with a specific audience in mind before, or with this level of scrutiny from myself on every decision. I feel like I could’ve been even harder on myself on the design to be honest. But that’s what iteration is for.

I encountered a lot of friction in the design process because I had to choose a “harder” way that would lead to better structure in the future. But it’s important to realize that that friction is there, that it’s helpful to work with it instead of around it, and to really question your own work.
