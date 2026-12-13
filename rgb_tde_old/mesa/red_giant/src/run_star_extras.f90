! ***********************************************************************
!
!   Copyright (C) 2010-2019  Bill Paxton & The MESA Team
!
!   this file is part of mesa.
!
!   mesa is free software; you can redistribute it and/or modify
!   it under the terms of the gnu general library public license as published
!   by the free software foundation; either version 2 of the license, or
!   (at your option) any later version.
!
!   mesa is distributed in the hope that it will be useful,
!   but without any warranty; without even the implied warranty of
!   merchantability or fitness for a particular purpose.  see the
!   gnu library general public license for more details.
!
!   you should have received a copy of the gnu library general public license
!   along with this software; if not, write to the free software
!   foundation, inc., 59 temple place, suite 330, boston, ma 02111-1307 usa
!
! ***********************************************************************

! MESA's standard run_star_extras, plus a radius-stop guard and nonlinear-tide
! output. The guard changes only when termination is armed.
!
! The cubic pressure coupling of nonlinear tides needs the adiabatic EOS derivative
!
!    (dGamma1/dlnRho)_s = (dGamma1/dlnRho)_T + (dGamma1/dlnT)_Rho * (Gamma3 - 1),
!
! at fixed entropy and composition, which the GYRE pulsation file does not contain.
!
! 1. Extra profile columns (every cell): the derivative, its two partials, Gamma1,
!    Gamma3, grad_ad, chiRho, chiT, Peos, and the mass fraction of every isotope.
! 2. pulse_extras.dat, written after the run: the same derivative and composition
!    on exactly the points of the GYRE file. MESA's own pulse-data routine maps
!    cell values to those points (face interpolation, centre point, and one-sided
!    values at composition double points); to reuse it, each quantity is placed
!    in s% gamma1 for one call and s% gamma1 is restored at once. The file also
!    repeats r, rho and Gamma_1 from an unmodified call, which must equal the
!    GYRE file's columns.

      module run_star_extras

      use star_lib
      use star_def
      use const_def
      use math_lib
      use eos_def, only: i_gamma1
      use chem_def, only: chem_isos, ih1, ihe3, ihe4

      implicit none

      integer, parameter :: n_eos_columns = 9

      contains

      subroutine extras_controls(id, ierr)
         integer, intent(in) :: id
         integer, intent(out) :: ierr
         type (star_info), pointer :: s
         ierr = 0
         call star_ptr(id, s, ierr)
         if (ierr /= 0) return
         s% extras_startup => extras_startup
         s% extras_start_step => extras_start_step
         s% extras_check_model => extras_check_model
         s% extras_finish_step => extras_finish_step
         s% extras_after_evolve => extras_after_evolve
         s% how_many_extra_history_columns => how_many_extra_history_columns
         s% data_for_extra_history_columns => data_for_extra_history_columns
         s% how_many_extra_profile_columns => how_many_extra_profile_columns
         s% data_for_extra_profile_columns => data_for_extra_profile_columns
         s% how_many_extra_history_header_items => how_many_extra_history_header_items
         s% data_for_extra_history_header_items => data_for_extra_history_header_items
         s% how_many_extra_profile_header_items => how_many_extra_profile_header_items
         s% data_for_extra_profile_header_items => data_for_extra_profile_header_items
      end subroutine extras_controls


      subroutine extras_startup(id, restart, ierr)
         integer, intent(in) :: id
         logical, intent(in) :: restart
         integer, intent(out) :: ierr
         type (star_info), pointer :: s
         ierr = 0
         call star_ptr(id, s, ierr)
         if (ierr /= 0) return
         ! lxtra is carried in MESA photos and restored on retry/restart.
         if (.not. restart) s% lxtra(1) = .false.
         call apply_radius_stop(s)
      end subroutine extras_startup


      integer function extras_start_step(id)
         integer, intent(in) :: id
         integer :: ierr
         type (star_info), pointer :: s
         ierr = 0
         call star_ptr(id, s, ierr)
         if (ierr /= 0) return
         call apply_radius_stop(s)
         extras_start_step = 0
      end function extras_start_step


      subroutine apply_radius_stop(s)
         type (star_info), pointer :: s
         ! Fresh pre-main-sequence models can initially exceed the target.
         ! Arm the native upper-radius limit after the model has been below it,
         ! so its next upward crossing is found with MESA's own stop tolerance.
         if (.not. s% x_logical_ctrl(1)) return
         if (.not. s% lxtra(1) .and. s% log_surface_radius < s% x_ctrl(1)) then
            s% lxtra(1) = .true.
            write(*, '(a, i0, a, es24.16, a, es24.16)') &
               'radius stop armed: model=', s% model_number, &
               ' logR=', s% log_surface_radius, ' target=', s% x_ctrl(1)
         end if
         if (s% lxtra(1)) then
            s% log_Rsurf_upper_limit = s% x_ctrl(1)
         else
            s% log_Rsurf_upper_limit = 1d99
         end if
      end subroutine apply_radius_stop


      integer function extras_check_model(id)
         integer, intent(in) :: id
         integer :: ierr
         type (star_info), pointer :: s
         ierr = 0
         call star_ptr(id, s, ierr)
         if (ierr /= 0) return
         extras_check_model = keep_going
      end function extras_check_model


      integer function how_many_extra_history_columns(id)
         integer, intent(in) :: id
         integer :: ierr
         type (star_info), pointer :: s
         ierr = 0
         call star_ptr(id, s, ierr)
         if (ierr /= 0) return
         how_many_extra_history_columns = 0
      end function how_many_extra_history_columns


      subroutine data_for_extra_history_columns(id, n, names, vals, ierr)
         integer, intent(in) :: id, n
         character (len=maxlen_history_column_name) :: names(n)
         real(dp) :: vals(n)
         integer, intent(out) :: ierr
         type (star_info), pointer :: s
         ierr = 0
         call star_ptr(id, s, ierr)
         if (ierr /= 0) return
      end subroutine data_for_extra_history_columns


      integer function how_many_extra_profile_columns(id)
         integer, intent(in) :: id
         integer :: ierr
         type (star_info), pointer :: s
         ierr = 0
         call star_ptr(id, s, ierr)
         if (ierr /= 0) return
         how_many_extra_profile_columns = n_eos_columns + s% species
      end function how_many_extra_profile_columns


      subroutine data_for_extra_profile_columns(id, n, nz, names, vals, ierr)
         integer, intent(in) :: id, n, nz
         character (len=maxlen_profile_column_name) :: names(n)
         real(dp) :: vals(nz,n)
         integer, intent(out) :: ierr
         type (star_info), pointer :: s
         integer :: j
         ierr = 0
         call star_ptr(id, s, ierr)
         if (ierr /= 0) return
         names(1) = 'dGamma1_dlnRho_s'
         vals(:,1) = adiabatic_dgamma1(s)
         names(2) = 'dGamma1_dlnRho_T'
         vals(:,2) = s% d_eos_dlnd(i_gamma1, 1:nz)
         names(3) = 'dGamma1_dlnT_Rho'
         vals(:,3) = s% d_eos_dlnT(i_gamma1, 1:nz)
         names(4) = 'gamma1'
         vals(:,4) = s% gamma1(1:nz)
         names(5) = 'gamma3'
         vals(:,5) = s% gamma3(1:nz)
         names(6) = 'grad_ad'
         vals(:,6) = s% grada(1:nz)
         names(7) = 'chiRho'
         vals(:,7) = s% chiRho(1:nz)
         names(8) = 'chiT'
         vals(:,8) = s% chiT(1:nz)
         names(9) = 'Peos'
         vals(:,9) = s% Peos(1:nz)
         do j = 1, s% species
            names(n_eos_columns + j) = trim(chem_isos% name(s% chem_id(j)))
            vals(:, n_eos_columns + j) = s% xa(j, 1:nz)
         end do
      end subroutine data_for_extra_profile_columns


      integer function how_many_extra_history_header_items(id)
         integer, intent(in) :: id
         integer :: ierr
         type (star_info), pointer :: s
         ierr = 0
         call star_ptr(id, s, ierr)
         if (ierr /= 0) return
         how_many_extra_history_header_items = 0
      end function how_many_extra_history_header_items


      subroutine data_for_extra_history_header_items(id, n, names, vals, ierr)
         integer, intent(in) :: id, n
         character (len=maxlen_history_column_name) :: names(n)
         real(dp) :: vals(n)
         type(star_info), pointer :: s
         integer, intent(out) :: ierr
         ierr = 0
         call star_ptr(id,s,ierr)
         if(ierr/=0) return
      end subroutine data_for_extra_history_header_items


      integer function how_many_extra_profile_header_items(id)
         integer, intent(in) :: id
         integer :: ierr
         type (star_info), pointer :: s
         ierr = 0
         call star_ptr(id, s, ierr)
         if (ierr /= 0) return
         how_many_extra_profile_header_items = 0
      end function how_many_extra_profile_header_items


      subroutine data_for_extra_profile_header_items(id, n, names, vals, ierr)
         integer, intent(in) :: id, n
         character (len=maxlen_profile_column_name) :: names(n)
         real(dp) :: vals(n)
         type(star_info), pointer :: s
         integer, intent(out) :: ierr
         ierr = 0
         call star_ptr(id,s,ierr)
         if(ierr/=0) return
      end subroutine data_for_extra_profile_header_items


      integer function extras_finish_step(id)
         integer, intent(in) :: id
         integer :: ierr
         type (star_info), pointer :: s
         ierr = 0
         call star_ptr(id, s, ierr)
         if (ierr /= 0) return
         extras_finish_step = keep_going
      end function extras_finish_step


      subroutine extras_after_evolve(id, ierr)
         integer, intent(in) :: id
         integer, intent(out) :: ierr
         type (star_info), pointer :: s
         real(dp), allocatable :: g(:), base(:,:), cols(:,:), vals(:)
         integer :: nz, nn, j, iounit
         ierr = 0
         call star_ptr(id, s, ierr)
         if (ierr /= 0) return
         if (trim(s% pulse_data_format) /= 'GYRE') return
         nz = s% nz

         ! Unmodified call: r, rho and Gamma_1 exactly as the GYRE file holds them.
         call star_get_pulse_data(id, s% pulse_data_format, &
            s% add_center_point_to_pulse_data, s% keep_surface_point_for_pulse_data, &
            s% add_atmosphere_to_pulse_data, g, base, ierr)
         if (ierr /= 0) return
         nn = size(base, 2)

         allocate(cols(8, nn), vals(nz))
         vals = adiabatic_dgamma1(s)
         call on_pulse_grid(id, s, vals, cols(1,:), ierr); if (ierr /= 0) return
         vals = s% d_eos_dlnd(i_gamma1, 1:nz)
         call on_pulse_grid(id, s, vals, cols(2,:), ierr); if (ierr /= 0) return
         vals = s% d_eos_dlnT(i_gamma1, 1:nz)
         call on_pulse_grid(id, s, vals, cols(3,:), ierr); if (ierr /= 0) return
         vals = s% gamma3(1:nz) - 1d0
         call on_pulse_grid(id, s, vals, cols(4,:), ierr); if (ierr /= 0) return
         vals = mass_fraction(s, ih1)
         call on_pulse_grid(id, s, vals, cols(5,:), ierr); if (ierr /= 0) return
         vals = mass_fraction(s, ihe3)
         call on_pulse_grid(id, s, vals, cols(6,:), ierr); if (ierr /= 0) return
         vals = mass_fraction(s, ihe4)
         call on_pulse_grid(id, s, vals, cols(7,:), ierr); if (ierr /= 0) return
         vals = 1d0 - mass_fraction(s, ih1) - mass_fraction(s, ihe3) - mass_fraction(s, ihe4)
         call on_pulse_grid(id, s, vals, cols(8,:), ierr); if (ierr /= 0) return

         open(newunit=iounit, file='pulse_extras.dat', status='replace', action='write')
         write(iounit, '(a, i0, 3(1x, es26.16e3))') '# n M R L: ', nn, g(1:3)
         write(iounit, '(a)') '# k r rho Gamma_1 dGamma1_dlnRho_s dGamma1_dlnRho_T ' // &
            'dGamma1_dlnT_Rho Gamma3_minus_1 X_h1 X_he3 X_he4 Z_rest'
         do j = 1, nn
            write(iounit, '(i6, 11(1x, es26.16e3))') j, base(1,j), base(6,j), base(9,j), cols(:,j)
         end do
         close(iounit)
         write(*, '(a, i0, a)') 'pulse_extras.dat written (', nn, ' points)'
      end subroutine extras_after_evolve


      ! (dGamma1/dlnRho)_s per cell, from MESA's own EOS partials.
      function adiabatic_dgamma1(s) result(d)
         type (star_info), pointer :: s
         real(dp) :: d(s% nz)
         d = s% d_eos_dlnd(i_gamma1, 1:s% nz) &
            + s% d_eos_dlnT(i_gamma1, 1:s% nz) * (s% gamma3(1:s% nz) - 1d0)
      end function adiabatic_dgamma1


      function mass_fraction(s, iso) result(x)
         type (star_info), pointer :: s
         integer, intent(in) :: iso
         real(dp) :: x(s% nz)
         integer :: j
         j = s% net_iso(iso)
         if (j > 0) then
            x = s% xa(j, 1:s% nz)
         else
            x = 0d0
         end if
      end function mass_fraction


      ! Cell values -> GYRE-file points, by MESA's own pulse-data routine (see top).
      subroutine on_pulse_grid(id, s, vals, out, ierr)
         integer, intent(in) :: id
         type (star_info), pointer :: s
         real(dp), intent(in) :: vals(:)
         real(dp), intent(out) :: out(:)
         integer, intent(out) :: ierr
         real(dp), allocatable :: saved(:), g(:), pd(:,:)
         allocate(saved(s% nz))
         saved = s% gamma1(1:s% nz)
         s% gamma1(1:s% nz) = vals
         call star_get_pulse_data(id, s% pulse_data_format, &
            s% add_center_point_to_pulse_data, s% keep_surface_point_for_pulse_data, &
            s% add_atmosphere_to_pulse_data, g, pd, ierr)
         s% gamma1(1:s% nz) = saved
         if (ierr /= 0) return
         out = pd(9, :)
      end subroutine on_pulse_grid

      end module run_star_extras
