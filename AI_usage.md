# AI Usage Log

## Tools Used
- ChatGPT

## Purpose
- Project planning.
- System architecture design.
- Code review and debugging.
- Documentation assistance.

## Development Log

## Development Log

| Stage | AI Assistance | Student Contribution | Validation |
|---|---|---|---|
| 01. Define | Suggested project objectives, scope, inputs, outputs and evaluation criteria | Reviewed project requirements and identified the main objectives | Compared with group assignment requirements |
| 02. Design | Proposed system architecture, folder structure and data flow | Created the GitHub repository and organized project directories | Verified repository structure |
| 03. Technology Selection | Explained the differences between Google Colab and VS Code | Selected VS Code, Python and GitHub Desktop for development | Confirmed suitability for CPU-based inference |
| 04. Environment Setup | Guided Python virtual environment configuration and dependency installation | Created a virtual environment using Python 3.12.6 and installed required packages | Verified Python interpreter, package imports and dependency compatibility |
| 05. Environment Debugging | Identified Python interpreter conflicts with Inkscape and PowerShell activation issues | Configured the correct Python interpreter and recreated the virtual environment after relocating the project | Verified virtual environment paths and executed pip check successfully |
| 06. Data Collection | Suggested traffic image sources and selection criteria | Selected a traffic image containing vehicles, pedestrians and riders | Verified image readability and resolution of 6000 × 4000 pixels |
| 07. Data Annotation | Suggested annotation guidelines, object classes and attribute definitions | Manually annotated objects using VGG Image Annotator (VIA) and assigned class, role and group attributes | Reviewed bounding boxes and exported annotations in JSON format |
| 08. Data Preparation | Assisted with file naming, directory organization and input verification | Corrected the annotation filename and placed input files in the project directories | Verified image and annotation file availability |
| 09. Ground Truth Loading | Provided code examples for loading images and parsing VIA JSON annotations | Integrated and executed image and annotation loading functions | Successfully loaded the original image and 23 annotated objects |
| 10. Bounding Box Validation | Generated validation logic for coordinates, dimensions, duplicate boxes and attribute consistency | Integrated the validation code and reviewed validation results | Confirmed 23 valid bounding boxes and 0 invalid bounding boxes |
| 11. Object Counting | Suggested an algorithm for counting vehicles, pedestrians and riders | Implemented and reviewed object counting logic | Confirmed 12 vehicles, 1 pedestrian, 10 riders and 23 total annotated objects |
| 12. Ground Truth Visualization | Provided OpenCV code examples for drawing bounding boxes and object labels | Configured visualization settings and reviewed the annotated image | Verified green bounding boxes for humans and yellow bounding boxes for vehicles |
| 13. Image Export | Guided image saving and preview implementation using OpenCV | Generated and inspected the annotated output image | Verified successful image export and original resolution of 6000 × 4000 pixels |
| 14. Code Refactoring | Suggested modular program design and generated reusable function implementations | Reorganized the visualization program into 8 functions and executed regression checks | Confirmed consistent object counts, validation results and image visualization |
| 15. Debugging | Identified the cause of the undefined regions variable during refactoring | Restored missing function calls and corrected the execution order | Successfully executed the program without NameError |
| 16. Main Entry Point | Explained the main function and Python module entry-point mechanism | Integrated main() and the __name__ guard | Verified direct execution and successful module import without automatic visualization |
| 17. Unit Testing | Generated 7 unit tests using Python unittest and explained testing strategies | Integrated and executed unit tests for bounding box validation and object counting | All 7 unit tests passed with 0 failures and 0 errors |
| 18. Version Control | Suggested commit conventions and version control practices | Managed project files, reviewed changes and committed completed development stages using GitHub Desktop | Verified previous commits and successful pushes to GitHub |