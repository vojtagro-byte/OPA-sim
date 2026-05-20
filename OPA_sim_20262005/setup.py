from setuptools import setup, find_packages

setup(
    name="OPA_sim", 
    version="4.0",  
    description="A brief description of your project",
    author="Vojtech Grossmann",  
    # author_email="", 
    # url="https://,"  
    packages=find_packages(),  # Automatically find and include packages in the project
    install_requires=[  
        'numpy', 
        'matplotlib',
          
    ],
    package_data={
        'inputs': 'inputs.json',
        }

)
