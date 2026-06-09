from setuptools import find_packages, setup

package_name = 'snack_classifier'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='COMP8430 Student',
    maintainer_email='student@example.com',
    description='Phase 4 deployment: YOLOv8-cls snack classifier ROS2 node',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'classifier        = snack_classifier.classifier_node:main',
            'classifier_effnet = snack_classifier.classifier_node_effnet:main',
            'classifier_onnx   = snack_classifier.classifier_node_onnx:main',
        ],
    },
)
