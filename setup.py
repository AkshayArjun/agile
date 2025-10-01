from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'agile'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'logs'), glob('logs/*.pt') + glob('logs/*.pkl')),
        *[
            (os.path.join('share', package_name, 'custom_urdf', os.path.dirname(os.path.relpath(f, 'urdf'))), [f])
            for f in glob('custom_urdf/**/*', recursive=True) if os.path.isfile(f)
        ],
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='akshay',
    maintainer_email='aakshay1114@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'test = agile.test:main',
            'fly = agile.fly:main',
            'crash = agile.crash:main',
            'hover = agile.hover_env:main',
            'crashed = agile.crashed:main',
        ],
    },
)
