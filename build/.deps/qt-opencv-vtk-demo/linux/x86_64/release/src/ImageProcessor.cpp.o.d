{
    depfiles_format = "gcc",
    depfiles = "ImageProcessor.o: src/ImageProcessor.cpp src/ImageProcessor.h  /usr/include/opencv4/opencv2/core.hpp  /usr/include/opencv4/opencv2/core/cvdef.h  /usr/include/opencv4/opencv2/core/version.hpp  /usr/include/opencv4/opencv2/core/hal/interface.h  /usr/include/opencv4/opencv2/core/cv_cpu_dispatch.h  /usr/include/opencv4/opencv2/core/base.hpp  /usr/include/opencv4/opencv2/opencv_modules.hpp  /usr/include/opencv4/opencv2/core/cvstd.hpp  /usr/include/opencv4/opencv2/core/cvstd_wrapper.hpp  /usr/include/opencv4/opencv2/core/neon_utils.hpp  /usr/include/opencv4/opencv2/core/vsx_utils.hpp  /usr/include/opencv4/opencv2/core/check.hpp  /usr/include/opencv4/opencv2/core/traits.hpp  /usr/include/opencv4/opencv2/core/matx.hpp  /usr/include/opencv4/opencv2/core/saturate.hpp  /usr/include/opencv4/opencv2/core/fast_math.hpp  /usr/include/opencv4/opencv2/core/types.hpp  /usr/include/opencv4/opencv2/core/mat.hpp  /usr/include/opencv4/opencv2/core/bufferpool.hpp  /usr/include/opencv4/opencv2/core/mat.inl.hpp  /usr/include/opencv4/opencv2/core/persistence.hpp  /usr/include/opencv4/opencv2/core/operations.hpp  /usr/include/opencv4/opencv2/core/cvstd.inl.hpp  /usr/include/opencv4/opencv2/core/utility.hpp  /usr/include/opencv4/opencv2/core/optim.hpp  /usr/include/opencv4/opencv2/core/ovx.hpp  /usr/include/opencv4/opencv2/core/cvdef.h  /usr/include/opencv4/opencv2/imgproc.hpp  /usr/include/opencv4/opencv2/./imgproc/segmentation.hpp\
",
    files = {
        "src/ImageProcessor.cpp"
    },
    values = {
        "/usr/bin/g++",
        {
            "-m64",
            "-fvisibility=hidden",
            "-fvisibility-inlines-hidden",
            "-O3",
            "-std=c++17",
            "-Isrc",
            "-I/usr/include/vtk-9.1",
            "-I/usr/include/x86_64-linux-gnu/qt6/QtCore",
            "-I/usr/include/x86_64-linux-gnu/qt6",
            "-I/usr/lib/x86_64-linux-gnu/qt6/mkspecs/linux-g++",
            "-I/usr/include/x86_64-linux-gnu/qt6/QtWidgets",
            "-I/usr/include/x86_64-linux-gnu/qt6/QtGui",
            "-I/usr/include/x86_64-linux-gnu/qt6/QtOpenGLWidgets",
            "-DQT_OPENGLWIDGETS_LIB",
            "-I/usr/include/x86_64-linux-gnu/qt6/QtOpenGL",
            "-DQT_OPENGL_LIB",
            "-DQT_WIDGETS_LIB",
            "-DQT_GUI_LIB",
            "-DQT_CORE_LIB",
            "-I/usr/include/opencv4",
            "-DNDEBUG"
        }
    }
}