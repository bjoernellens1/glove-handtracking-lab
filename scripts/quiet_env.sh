#!/usr/bin/env bash

export GLOG_minloglevel="${GLOG_minloglevel:-2}"
export GLOG_v="${GLOG_v:--1}"
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-2}"
export ABSL_MIN_LOG_LEVEL="${ABSL_MIN_LOG_LEVEL:-2}"
