set_project("qt-opencv-vtk-demo")
set_version("0.1.0")

add_rules("mode.debug", "mode.release")

-- 手动指定 VTK 的头文件和库文件路径。
local vtk_include_dir = get_config("vtk_include") or "/usr/include/vtk-9.1"
local vtk_lib_dir = get_config("vtk_lib") or "/usr/lib/x86_64-linux-gnu"

-- 第三阶段补齐高度图渲染所需的 VTK 依赖。
local vtk_libs = {
    path.join(vtk_lib_dir, "libvtkCommonCore-9.1.so"),
    path.join(vtk_lib_dir, "libvtkCommonColor-9.1.so"),
    path.join(vtk_lib_dir, "libvtkCommonDataModel-9.1.so"),
    path.join(vtk_lib_dir, "libvtkCommonExecutionModel-9.1.so"),
    path.join(vtk_lib_dir, "libvtkCommonTransforms-9.1.so"),
    path.join(vtk_lib_dir, "libvtkRenderingCore-9.1.so"),
    path.join(vtk_lib_dir, "libvtkRenderingOpenGL2-9.1.so"),
    path.join(vtk_lib_dir, "libvtkRenderingUI-9.1.so"),
    path.join(vtk_lib_dir, "libvtkRenderingFreeType-9.1.so"),
    path.join(vtk_lib_dir, "libvtkRenderingAnnotation-9.1.so"),
    path.join(vtk_lib_dir, "libvtkRenderingLOD-9.1.so"),
    path.join(vtk_lib_dir, "libvtkInteractionStyle-9.1.so"),
    path.join(vtk_lib_dir, "libvtkInteractionWidgets-9.1.so"),
    path.join(vtk_lib_dir, "libvtkFiltersCore-9.1.so"),
    path.join(vtk_lib_dir, "libvtkFiltersGeneral-9.1.so"),
    path.join(vtk_lib_dir, "libvtkFiltersGeometry-9.1.so"),
    path.join(vtk_lib_dir, "libvtkFiltersSources-9.1.so"),
    path.join(vtk_lib_dir, "libvtkIOImage-9.1.so"),
    path.join(vtk_lib_dir, "libvtkGUISupportQt-9.1.so.1")
}

option("vtk_include")
    set_default(vtk_include_dir)
    set_showmenu(true)
    set_description("VTK include directory")
option_end()

option("vtk_lib")
    set_default(vtk_lib_dir)
    set_showmenu(true)
    set_description("VTK library directory")
option_end()

target("qt-opencv-vtk-demo")
    set_kind("binary")
    set_languages("cxx17")

    add_files("src/*.cpp")
    add_headerfiles("src/*.h")

    -- 项目自身头文件目录。
    add_includedirs("src")

    -- 直接调用系统 pkg-config 生成 Qt6 与 OpenCV 的编译和链接参数。
    -- 第三阶段补充 Qt6OpenGLWidgets，兼容后续启用真实 QVTK Qt 集成路径。
    add_cxxflags("$(shell pkg-config --cflags Qt6Core Qt6Widgets Qt6OpenGLWidgets opencv4)", {force = true})
    add_ldflags("$(shell pkg-config --libs Qt6Core Qt6Widgets Qt6OpenGLWidgets opencv4)", {force = true})

    -- 手动注入 VTK 的头文件和库文件。
    add_includedirs(vtk_include_dir)
    add_linkdirs(vtk_lib_dir)
    add_rpathdirs(vtk_lib_dir)
    add_ldflags(table.unpack(vtk_libs))
    add_syslinks("X11", "GL")
