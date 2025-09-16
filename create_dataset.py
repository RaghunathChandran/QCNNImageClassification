import splitfolders
import os
import shutil
import random


def create_train_test_validation_data():
    """
    This function splits the dataset into training, validation, and testing sets.
    It uses the splitfolders library to perform the split.
    """
    # Specify the input and output directories
    input_folder = "\celebrityfacesdataset"
    output_folder = "\dataset"
    print("Splitting dataset...")

    # Split with a ratio of 80% training, 10% validation, and 10% testing.
    # 'seed' ensures the split is reproducible.
    splitfolders.ratio(input_folder, output=output_folder, seed=42, ratio=(0.8, 0.1, 0.1))

    print("Dataset split into training, validation, and testing sets.")

def create_train_val_split(main_directory, train_ratio=0.6):
    """
    Creates train and validation subdirectories from a main directory.
    
    Args:
        main_directory (str): Path to the directory containing class subdirectories.
        train_ratio (float): The ratio of images to allocate for the training set.
    """
    
    # Define the new directories
    train_dir = os.path.join(main_directory, 'train')
    val_dir = os.path.join(main_directory, 'val')

    # Create the new directories if they don't exist
    for new_dir in [train_dir, val_dir]:
        if not os.path.exists(new_dir):
            os.makedirs(new_dir)

    # Loop through each class subdirectory
    for class_name in os.listdir(main_directory):
        class_path = os.path.join(main_directory, class_name)
        
        # Skip files that are not directories
        if not os.path.isdir(class_path):
            continue

        # Create class subdirectories in train and val
        train_class_dir = os.path.join(train_dir, class_name)
        val_class_dir = os.path.join(val_dir, class_name)
        os.makedirs(train_class_dir, exist_ok=True)
        os.makedirs(val_class_dir, exist_ok=True)

        # Get all image file paths and shuffle them
        image_files = [f for f in os.listdir(class_path) if os.path.isfile(os.path.join(class_path, f))]
        random.shuffle(image_files)

        # Calculate the split point
        num_train = int(len(image_files) * train_ratio)
        train_images = image_files[:num_train]
        val_images = image_files[num_train:]

        # Move files to their respective directories
        for img_file in train_images:
            shutil.move(os.path.join(class_path, img_file), os.path.join(train_class_dir, img_file))
        
        for img_file in val_images:
            shutil.move(os.path.join(class_path, img_file), os.path.join(val_class_dir, img_file))
            
        # Remove the now empty class directory from the main directory
        os.rmdir(class_path)

if __name__ == "__main__":
    #create_train_test_validation_data() //Not working properly
    
    create_train_val_split('celebrityfacesdataset', train_ratio=0.8)
    #create_train_val_split('devdata', train_ratio=0.6)