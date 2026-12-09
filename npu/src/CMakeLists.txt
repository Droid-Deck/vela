cmake_minimum_required(VERSION 3.22)
project(fsr4npud LANGUAGES CXX)

option(FSR4NPUD_AS_LIBRARY "Build the embeddable daemon library" OFF)
option(FSR4NPUD_CLEAN_QNN_ABI "Build without the QAIRT SDK headers" OFF)
option(BUILD_SHARED_LIBS "Build the library as a shared object" OFF)
set(QNN_SDK_ROOT "$ENV{QNN_SDK_ROOT}" CACHE PATH "Root of the QAIRT SDK")

if(FSR4NPUD_AS_LIBRARY)
    add_library(fsr4npud fsr4npud.cpp)
    target_compile_definitions(fsr4npud PRIVATE FSR4NPUD_AS_LIBRARY=1)
    target_include_directories(fsr4npud PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
    set_target_properties(fsr4npud PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON)
    if(BUILD_SHARED_LIBS)
        set(export_map "${CMAKE_CURRENT_SOURCE_DIR}/fsr4npud.exports")
        target_link_options(fsr4npud PRIVATE "LINKER:--version-script,${export_map}")
        set_property(TARGET fsr4npud APPEND PROPERTY LINK_DEPENDS "${export_map}")
    endif()
else()
    add_executable(fsr4npud fsr4npud.cpp)
endif()

target_compile_features(fsr4npud PRIVATE cxx_std_17)
if(FSR4NPUD_CLEAN_QNN_ABI)
    target_compile_definitions(fsr4npud PRIVATE FSR4NPUD_CLEAN_QNN_ABI=1)
else()
    target_include_directories(fsr4npud PRIVATE "${QNN_SDK_ROOT}/include/QNN")
endif()

find_package(Threads REQUIRED)
target_link_libraries(fsr4npud PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
if(ANDROID)
    target_link_libraries(fsr4npud PRIVATE android log)
    # A static archive propagates the link option to its final shared object.
    if(FSR4NPUD_AS_LIBRARY AND NOT BUILD_SHARED_LIBS)
        target_link_options(fsr4npud INTERFACE "LINKER:-z,max-page-size=16384")
    else()
        target_link_options(fsr4npud PRIVATE "LINKER:-z,max-page-size=16384")
    endif()
endif()
