---
layout: project
name: note-transfer
description: Handwritten notes to formatted markdown
link: github.com/gjburke/note-transfer
logo: /assets/images/for-projects/note-transfer/note-transfer.png
stack: 
 - Python
 - FastAPI
 - Ultralytics
 - HuggingFace
areas:
 - Computer Vision
 - ML Engineering
year: 2026
number: 3
featured: true
---

{{ page.description }}

![Note transfer splash illustration](/assets/images/for-projects/note-transfer/splash.png)

**Areas:** {{ page.areas | join: ", " }}

**Technologies:** {{ page.stack | join: ", " }}

This project is on hiatus, I'm still deciding what I should do with it. I started it in May 2025 and have worked on it when I have the bandwidth since then. I'm looking to have a working version by the end of January 2026.

**Status:** Semi-completed, was [deployed](https://note-transfer-gjburke.vercel.app/) but GCP credits ran out

---

## Overview

I like to write all of my notes (have heard it's better for memory, and doing equations/diagrams/figures is much easier). But I'd also like to be able to access them whenever, search them, and generally work with them as data/knowledge. So I'm building this tool to be able to convert my notes (and eventually others too) into a structured document that works a lot better with computers.

The note transfer tool is  built to parse written notes into a text tree, allowing for digitization and export into formats such as markdown and html. It uses Ultralytics's YOLO detection models for structure recognition and Microsoft's TrOCR model for text recognition. Through a simple interface built with Svelte, TypeScript, and TailwindCSS, users will be able to upload their scanned documents and convert them to a structured markdown document.

---

## Approach

This is the original approach, and I'm considering rebuilding this whole pipeline using MLLMs since modern models can one-shot this type of stuff.

### Segmentation

The pipeline starts with page segmentation, which segments off the different sections of the document (header vs content) and then segments the lines into their textual functions (text vs bullet).

1. **YOLOv11-OBB** - We use Ultralytic's oriented bounding box model to identify the main sections of the page while accounting for different skews and rotations that could appear during scanning. With these, we are able to section off the page into small enough chunks for our by-line model.

2. **YOLOv11** - We use Ultralytic's detection model to segment and classify the different types of text by-line. This includes bounding text, unordered bullets, and ordered bullets (will be expanded into figures as well). From this, we now have lines of text that feed well into our text recognition model.

### Parsing Document Structure

As we segment everything by line, we save each of the segmentations and their class. Once all the pages have been segmented, we can determine the overall tree-like structure of the document utilizing their relative positions. There's a lot of rules and philosophy that goes into how we might parse these, and they are definitely subject to change, especially as documents get more complex. So right now, I'll focus on the two main steps:

1. **Sections** - The most important part here is the horizontal alignment. Here, we use DBSCAN to determine the indentation groups of each of the sections. If two sections are in the same group, they are the same depth in the tree. Right now, the header vs section doesn't necessarily mean that the header is a parent, only if it's less indented than the section does that work.

2. **Lines** - It combines both vertical pair-finding and horizontal group-finding, along with some class-based logic. The parent of a line is whatever section it is in. The vertical pair-finding is done to pair bullets and text on the same line, and the horizontal grouping is similar to the section parsing. With that information, we are able to parse text as children of their bullet points if needed. Basically, all classes except text are organizational, and text is the only one that holds any... text.

From this, the final document tree is structured in a way that reflects the alignmnet, indentation, and stylings of the text in the original scanned document.

### Recognition

Each image associated with text is put through preprocessing and then text prediciton.

1. **Preprocessing** - Each detected line of text is rotated to horizontal, cropped from the overall image, and passed through the standard TrOCR image processor

2. **Predicting** - Microsoft's pretrained TrOCR model, ran through ONNX runtime, recognizes the handwritten text and stores it in the document tree

### Conversion

From the document tree, we use a standard preorder traversal through the different nodes. Node class and depth determines its formatting and indentation.

# Deployment

The frontend is simple, deployed on vercel. The backend is containerized in docker, with the TrOCR model exported to an ONNX runtime, with everything uploaded to Google Cloud Run.

---

## Challenges

### Model-specific Needs

Each model has its own needs for preprocessing, labeling, training, and utilization. It is an interesting problem making sure that these are all balanced properly, with each model staying within their bounds of practicality so that each can be utilized to the fullest.

For example, I recently retrained my segmentation models to stop trying to handle the alignment of the segmentations since it was "out of scope" for them. Instead, I shifted that to my segment parsing logic, allowing me to more precisely control how I parse a document rather than leaving it up to a model.

### Text Recognition

This was something I haven't gotten over yet. The TrOCR model is just not good enough for my handwriting. I'll go over more in the main limitation.

---

## Results

### Outcome

Document parsing looked like this:

![Original scan and model detections](/assets/images/for-projects/note-transfer/detections.png)

For the section bounding-box detection across header and section classes:

| Precision | Recall | mAP50 | mAP50–95 |
|-----------|--------|-------|----------|
| 0.916 | 0.951 | 0.976 | 0.835 |

For the by-line bounding-box detection across text, bullets, and figures:

| Precision | Recall | mAP50 | mAP50–95 |
|-----------|--------|-------|----------|
| 0.928 | 0.913 | 0.957 | 0.661 |

Final text detection from the TrOCR model was very poor. I'll explain in limitations.

### Limitations

The main limitation for thsi project was well-labeled data. For my specific models that I wanted to train, I had to hand-label scanned pages of my own documents. This took a while and led to me not having that much high-quality data (only 73 labeled pages for section detection, 154 section crops for line detection, and 537 text crops for TrOCR tuning)

With my specific handwriting, the Microsoft TrOCR model does not do well at all. I tried doing some post-training with my own labelled data, but collecting the data and labelling myself meant my dataset was not on the order of magnitude it needed to be. Thus, it led to very poor performance on the final step.

Since the final text detection was so poor, I didn't even try to test the overall conversion. Funnily enough, I tested ChatGPT at this task a little while after completing this first run of the project. It one-shot it. Of course, it was probably a bit more computationally expensive, but I'm definitely considering rebuilding this pipeline with something like that at the core rather than this system.

---

## Reflection

Although this project didn't end up fully functional, I still feel like I have gained a lot of experience. Mainly, I've been learning all of the considerations that go into building a robust system of Machine Learning models and Artificial Intelligence. It also gave me some more experience working with Google Cloud and Docker.

As I mentioned before in my limitations, I'm considering rebuilding this pipeline with something of a MLLM that can essentially one-shot the task. It might help me learn how to create evals and tests for those things and build out gaurdrails around them. 

Once I have a basic system built out, I'll have many opportunities to improve it, which is exciting! I have a few paths that will allow me to explore further into different ML techniques:

- Fine-tuning with my own hand-writing
- Expanding parsing capabilities to much more complex document styles and organizations
- Building a system so anyone can fine-tune the segmentation or detection

There's many opportunities to keep building this out, maybe integrating it into a larger note-taking system. So with some time available, I'll be able to keep learning through this project.
