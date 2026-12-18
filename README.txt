Quick guide:
Just read the prompts

Detailed guide
The code has multiple lines that were useful for the experiments I was performing. However, may be considered useless. 
These functions are marked as non-essential with comments in the code.

To begin you are required to get all packages to run the code. However, one of the packages can be a hassle. 
The for the pyzed.sl package you need to download NVIDIA CUDA and ZED SDK through (https://docs.stereolabs.com/docs/development/api-languages/python). 
This is a documentation site with steps to help you through the installation process.

Otherwise if you don't want to download or use the pyzed.sl function/package, you can also comment the following lines:

1213-1242 excl(1230-1231)
1025-1048
28-86
20-21
8(obviously)

This code is run by simply using the run button in visual studio code there is no special command you have to input to run it.

The code will then prompt you for a couple of answers. Since I'm leaving the experiment code in the first question is:
Please input, which data file you would wish to access from: First Day (1), Second Day (2), Winged(3)
Most of the stuff that is trajectory related is saved in Winged folder so answer 3

The code then asks: 
Choose experiment: Straight(1), Rectangle(2), Rotation(3), Contour (Hemisphere)(4), Contour (Skates)(5),  Draw(6), Railroad(7)
for functions most similar to just trajectory tracking I recommend using Draw (6), though I do recommend creating a different code just to run the trajectories instead of having to run through these these all the time.

The next question:
Please select a direction for the gravity relative to the base plate X(0), Y(1), Z(2)
This is to know where the gravity is pointing relative to the base plate. For example, if the base plate is simply on a table with the markers facing away from the table, the gravity would be on the Z-axis.
Since the X and Y axis are in plane, while the Z-axis is perpendicular to the marker plane (basically the part that is between the four corners of a marker)

Then the code will ask:
Gravity direction (+/-): If the markers are facing the ceiling then the Z-axis is too so the gravity would be in the negative Z direction relative to the base plate

Next:
Autoplay: Active(1), Inactive(2)
The prompt asks if you'd like to run through each trajectory one by one or all in a continous flow. This allows you to also choose at what frame you'd like to start and end at

next:
Would you like axes with that?: Yes(1), No (2)
Asks if you would like to have the reference axes for each position for the graphs. It is kind of just for visualization, though it can be nice to see how the orientation of the device is tracked during a trajectory

next
Please input the fps of the video files. Only enter 0 if there is a CSV file available
There was no way for the SVO2 files to retrieve the fps (unless I missed something), so I added an input for that so the calculations later would work. Though if you're using BOTA, the CSV files contain the necessary info to calculate the fps.
So you can just enter 0, so that the code uses that info instead.

nex
Please insert the weight on the sensing side of the force sensor (in kg)
For gravity compensation, it is important to know what the sensor should compensate for, so end effector tool weight mostly.



Current file structure:
Main folder
    python file
    Marker library folder
        baseplate(Correct orientation).coord_systems_rel_Trial_fileCoM_semicolon
        LFD_handle_REV-1.1_WC.coord_systems_rel_test_fileCoM_semicolon_version4

    experiment + trajectory files
        Trajectory folder (contains all recorded trajectories for processing)
            Specific folders for conducted experiments 
                Individual recordings for an experiment
                    For ZED recordings:
                    individual SVO2 files

                    For BOTA recordings:
                    zed_zed_node_rgb_color_rect_image_compressed (folder with images)
                    lfdws_contour_11.csv 
    Pathing files
        individual experiment names
            CSV files to feed the robot arm


Some extra's
"for f in newImgPath.iterdir():" will iterate through a selected directory "newImgPath"
"if file.is_file() and file.suffix.lower() == ".svo2":" is to check if the selected thing is a file and is a .svo2 file